#include "armcontrol/motor_protocol.h"
#include <pty.h>
#include <limits>
#include <iostream>
#include <vector>

using namespace robot_motor;
void require(bool ok, int line = __builtin_LINE()) {
  if (!ok) throw std::runtime_error("Motor protocol regression at line " + std::to_string(line));
}

void wait_for_input(int fd, size_t size) {
  const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  int available = 0;
  do {
    require(ioctl(fd, FIONREAD, &available) == 0);
    if (static_cast<size_t>(available) >= size) return;
    usleep(50);
  } while (std::chrono::steady_clock::now() < limit);
  throw std::runtime_error("Timed out waiting for PTY bytes");
}

template<class Predicate>
void wait_until(Predicate predicate, int line = __builtin_LINE()) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!predicate()) {
    if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("Timed out waiting at line " + std::to_string(line));
    usleep(50);
  }
}

int main() {
  const Limits limits{12.5, 45, 30};
  // Golden packet from the original 16/12-bit mapping, including midpoint truncation.
  require(MotorControl::encode_mit(limits, 200, 5, 0, 0, 0) ==
          std::array<uint8_t, 8>{0x7f, 0xff, 0x7f, 0xf6, 0x66, 0xff, 0xf7, 0xff});
  for (const auto bad : {std::numeric_limits<float>::quiet_NaN(), 13.0f}) {
    bool rejected = false;
    try { MotorControl::encode_mit(limits, 200, 5, bad, 0, 0); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
  }
  int master, slave;
  char name[128];
  require(openpty(&master, &slave, name, nullptr, nullptr) == 0);
  auto serial = std::make_shared<SerialPort>(name, B921600, 0);
  Motor motor, other;
  motor.configure(6, 22, limits);
  other.configure(7, 23, limits);
  MotorControl control(serial);
  control.addMotor(&motor);
  control.addMotor(&other);
  const auto never = std::chrono::steady_clock::time_point{};
  ReceiveFrame feedback{0xaa, 0x11, 8, 22, {0x16, 0xbf, 0xff, 0xbf, 0xfb, 0xff, 30, 31}, 0x55};
  auto inject = [&](const void* bytes, size_t size) {
    require(::write(master, bytes, size) == static_cast<ssize_t>(size));
  };
  // Deterministically start with more than a batch already in the kernel.
  std::vector<ReceiveFrame> flood(192, feedback);
  for (size_t i = 1; i < flood.size(); i += 2) flood[i].can_id = 23;
  inject(flood.data(), flood.size() * sizeof(feedback));
  wait_for_input(slave, flood.size() * sizeof(feedback));
  require(control.init());
  uint64_t total = flood.size();
  auto await_frames = [&](size_t more) {
    total += more;
    wait_until([&] { return control.rx_stats().frames == total; });
  };
  await_frames(0);
  require(!control.rx_stats().backlog && control.rx_stats().budget_hits > 0);
  require(motor.take_feedback_snapshot().stamp == never && other.take_feedback_snapshot().stamp == never);

  inject(&feedback, 7);
  usleep(2000);
  require(motor.feedback_health()[0] == 1e9);
  inject(reinterpret_cast<const uint8_t*>(&feedback) + 7, 9);
  await_frames(1);
  require(motor.take_feedback_snapshot().stamp != never);
  require(other.take_feedback_snapshot().stamp == never);
  require(std::abs(motor.Get_Position() - 6.25) < .001);
  require(std::abs(motor.Get_Velocity() - 22.5) < .03);
  require(std::abs(motor.Get_effort() - 15) < .03);
  require(motor.GetErrCode() == 1 && motor.feedback_health()[2] == 30);
  const auto q = motor.Get_Position();
  control.receive_feedback(99, feedback.data);
  require(motor.Get_Position() == q);
  feedback.data[4] = 3;
  feedback.data[5] = 0xff;
  control.receive_feedback(0, feedback.data);
  require(motor.Get_effort() < 0);

  std::array<uint8_t, 3 + sizeof(feedback)> misaligned{0xaa, 0xff, 0x42};
  std::memcpy(misaligned.data() + 3, &feedback, sizeof(feedback));
  inject(misaligned.data(), misaligned.size());
  await_frames(1);
  require(control.rx_stats().discarded_bytes == 3);
  auto generation = motor.take_feedback_snapshot().generation;
  auto put_frames = [&](int count) {
    std::vector<ReceiveFrame> frames;
    for (int i = 0; i < count; ++i) {
      ++generation;
      feedback.data[1] = static_cast<uint8_t>(generation >> 8);
      feedback.data[2] = static_cast<uint8_t>(generation);
      frames.push_back(feedback);
    }
    inject(frames.data(), frames.size() * sizeof(feedback));
    await_frames(frames.size());
    const auto sample = motor.take_feedback_snapshot();
    const auto range = motor.limits().position;
    const float expected_q = static_cast<uint16_t>(generation) * (2 * range / 65535) - range;
    require(sample.generation == generation && std::abs(sample.q - expected_q) < 1e-5);
    require(sample.stamp != never && !control.rx_stats().backlog);
  };
  // No status queries or MIT writes: both the burst and every following
  // encoder packet must be drained by the receiver alone.
  put_frames(25);
  for (int i = 1; i <= 1000; ++i) put_frames(i % 10 == 0 ? 2 : 1);

  ReceiveFrame overcurrent = feedback, overload = feedback;
  overcurrent.data[0] = 0xa6;
  overload.command = 0xee;
  overload.data[0] = 0xe6;
  const std::array<ReceiveFrame, 4> transient{overcurrent, overcurrent, overload, feedback};
  inject(transient.data(), sizeof(transient));
  await_frames(4);
  const auto fault = motor.take_feedback_snapshot();
  require(fault.error == 10 && fault.fault_mask == ((1u << 10) | (1u << 14)) && fault.fault_events == 2);
  require(fault.generation == generation + 3);
  const auto recovered = motor.take_feedback_snapshot();
  require(recovered.error == 1 && recovered.fault_mask == 0 && recovered.fault_events == 2);

  // Host timestamp across a fragmented reply must not be renewed merely
  // because the final bytes reached the host much later.
  inject(&feedback, 7);
  usleep(15000);
  inject(reinterpret_cast<const uint8_t*>(&feedback) + 7, 9);
  await_frames(1);
  require(motor.feedback_health()[0] >= .010);

  feedback.can_id = 23;
  inject(&feedback, sizeof(feedback));
  await_frames(1);
  require(other.take_feedback_snapshot().stamp != never);
  require(fcntl(master, F_SETFL, fcntl(master, F_GETFL) | O_NONBLOCK) == 0);
  SendFrame sent{};
  require(::read(master, &sent, sizeof(sent)) < 0 && errno == EAGAIN);
  control.refresh_motor_status(motor);
  wait_for_input(master, sizeof(sent));
  require(::read(master, &sent, sizeof(sent)) == sizeof(sent));
  require(sent.can_id == 0x7ff && sent.data[0] == 6 && sent.data[2] == 0xcc);

  // Pause tty output while RX exercises the same descriptor. A blocked
  // write cannot starve the reader or leave shutdown waiting without limit.
  std::array<uint8_t, 4096> padding{};
  require(tcflow(slave, TCOOFF) == 0);
  std::atomic<bool> writer_done{false};
  std::atomic<int> blocked{0};
  std::thread stalled_tx([&] {
    for (int i = 0; i < 20; ++i) {
      if (serial->send(padding.data(), sizeof(SendFrame)) != sizeof(SendFrame)) ++blocked;
    }
    writer_done = true;
  });
  wait_until([&] { return blocked > 0; });
  inject(&feedback, sizeof(feedback));
  await_frames(1);
  const bool concurrent_rx = !writer_done;
  stalled_tx.join();
  require(blocked == 20 && concurrent_rx);
  // After a zero-byte timeout a later complete packet is still usable.
  require(tcflow(slave, TCOON) == 0);
  control.refresh_motor_status(motor);
  wait_for_input(master, sizeof(sent));
  require(::read(master, &sent, sizeof(sent)) == sizeof(sent) && sent.can_id == 0x7ff);
  // Force a partial write with an oversized synthetic frame. No subsequent
  // header can be emitted on that descriptor, even after draining the peer.
  std::vector<uint8_t> large(131072, 0x5a);
  const auto partial = serial->send(large.data(), large.size());
  require(partial > 0 && static_cast<size_t>(partial) < large.size());
  size_t drained = 0;
  wait_until([&] {
    const ssize_t n = ::read(master, padding.data(), padding.size());
    if (n > 0) drained += static_cast<size_t>(n);
    return drained == static_cast<size_t>(partial);
  });
  require(serial->send(padding.data(), sizeof(SendFrame)) == -1);
  require(::read(master, padding.data(), padding.size()) < 0 && errno == EAGAIN);

  // Unsolicited encoder updates must not clear a broken TX link.
  bool partial_failed = false;
  try { control.refresh_motor_status(motor); }
  catch (const std::runtime_error&) { partial_failed = true; }
  require(partial_failed);
  inject(&feedback, sizeof(feedback));
  await_frames(1);
  inject(&feedback, sizeof(feedback));
  await_frames(1);
  require(control.rx_stats().pending_bytes == -1 && control.rx_stats().backlog);

  close(slave);
  close(master);
  wait_until([&] { return control.rx_stats().backlog && control.rx_stats().io_errors > 0; });
  bool write_failed = false;
  try { control.refresh_motor_status(motor); }
  catch (const std::runtime_error&) { write_failed = true; }
  require(write_failed);
  require(motor.feedback_health()[0] == 1e9 && other.feedback_health()[0] == 1e9);
  std::cout << "Motor protocol, independent full-duplex RX, bounded TX, burst recovery, faults PASS\n";
}
