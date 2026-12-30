#pragma once

#ifdef USE_CAN_COMMUNICATION
#include "socketcan.h"
#else
#include "serial_port.h"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unistd.h>
#include <thread>

namespace robot_motor {
struct Limits {
  float position, velocity, effort;
};

// Preserve the existing USB-CAN wire format; no motor-vendor assumption.
#pragma pack(push, 1)
struct ReceiveFrame {
  uint8_t header, command, flags;
  uint32_t can_id;
  uint8_t data[8], end;
};
struct SendFrame {
  uint8_t header[2] = {0x55, 0xAA};
  uint8_t length = 0x1e, command = 0x03;
  uint32_t count = 1, interval = 10;
  uint8_t id_type = 0;
  uint32_t can_id = 0;
  uint8_t frame_type = 0, length_data = 8, id_acc = 0, data_acc = 0;
  uint8_t data[8] = {}, crc = 0;
};
#pragma pack(pop)
static_assert(sizeof(ReceiveFrame) == 16 && sizeof(SendFrame) == 30);

struct FeedbackSnapshot {
  float q, dq, effort;
  uint8_t error, mos, rotor;
  // SERIAL: lower bound on host arrival time. The bridge carries no motor
  // sample timestamp. A default timestamp denotes unknown/untrusted data.
  std::chrono::steady_clock::time_point stamp;
  uint64_t generation, fault_events;
  uint16_t fault_mask;
};

struct RxStats {
  int pending_bytes = 0;  // Unread after the bounded drain, -1 on I/O error.
  bool backlog = false;
  uint64_t frames = 0, discarded_bytes = 0, budget_hits = 0, io_errors = 0;
};

class Motor {
public:
  void configure(uint32_t slave, uint32_t master, Limits limits) {
    slave_ = slave;
    master_ = master;
    limits_ = limits;
  }
  uint32_t GetSlaveId() const { return slave_; }
  uint32_t GetMasterId() const { return master_; }
  Limits limits() const { return limits_; }
  void receive_data(float q, float dq, float effort, uint8_t err, uint8_t mos, uint8_t rotor,
      std::chrono::steady_clock::time_point stamp = std::chrono::steady_clock::now()) {
    std::lock_guard<std::mutex> lock(mutex_);
    q_ = q; dq_ = dq; effort_ = effort;
    update_status(err);
    mos_ = mos; rotor_ = rotor;
    stamp_ = stamp;
    ++generation_;
  }
  void receive_error(uint8_t err) {
    std::lock_guard<std::mutex> lock(mutex_);
    update_status(err);
  }
  void invalidate_feedback() {
    std::lock_guard<std::mutex> lock(mutex_);
    stamp_ = {};
  }
  FeedbackSnapshot take_feedback_snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    FeedbackSnapshot sample{q_, dq_, effort_, first_fault_ ? first_fault_ : err_, mos_, rotor_,
                            stamp_, generation_, fault_events_, fault_mask_};
    first_fault_ = 0;
    fault_mask_ = 0;
    return sample;
  }
  float Get_Position() const { std::lock_guard<std::mutex> lock(mutex_); return q_; }
  float Get_Velocity() const { std::lock_guard<std::mutex> lock(mutex_); return dq_; }
  // Driver feedback in protocol units; not calibrated joint-output torque.
  float Get_effort() const { std::lock_guard<std::mutex> lock(mutex_); return effort_; }
  uint8_t GetErrCode() const { std::lock_guard<std::mutex> lock(mutex_); return err_; }
  std::array<double, 4> feedback_health() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const double age = stamp_.time_since_epoch().count() == 0 ? 1e9 :
      std::chrono::duration<double>(std::chrono::steady_clock::now() - stamp_).count();
    return {age, double(err_), double(mos_), double(rotor_)};
  }
  static const char* error_code_to_string(uint8_t code) {
    switch (code) {
      case 0: return "失能";
      case 1: return "使能";
      case 8: return "超压";
      case 9: return "欠压";
      case 10: return "过电流";
      case 11: return "MOS 过温";
      case 12: return "电机线圈过温";
      case 13: return "通讯丢失";
      case 14: return "过载";
      default: return "未知错误";
    }
  }
private:
  // Caller holds mutex_. Status-only packets must not refresh encoder time.
  void update_status(uint8_t code) {
    code &= 0x0f;
    if (code > 1) {
      if (code != err_) ++fault_events_;
      if (!first_fault_) first_fault_ = code;
      fault_mask_ |= static_cast<uint16_t>(1u << code);
    }
    err_ = code;
  }
  uint32_t slave_ = 0, master_ = 0;
  Limits limits_{};
  mutable std::mutex mutex_;
  float q_ = 0, dq_ = 0, effort_ = 0;
  uint8_t err_ = 0, mos_ = 0, rotor_ = 0;
  uint8_t first_fault_ = 0;
  uint16_t fault_mask_ = 0;
  uint64_t generation_ = 0, fault_events_ = 0;
  std::chrono::steady_clock::time_point stamp_{};
};

class MotorControl {
public:
#ifdef USE_CAN_COMMUNICATION
  explicit MotorControl(std::string bus) : bus_(std::move(bus)) {}
  bool init() {
    socket_ = std::make_shared<SocketCAN>();
    return socket_->open(bus_, [this](const can_frame& frame) {
      if (frame.can_dlc == 8 && !(frame.can_id & (CAN_RTR_FLAG | CAN_ERR_FLAG)))
        receive_feedback(frame.can_id & CAN_SFF_MASK, frame.data);
    }, 95);
  }
#else
  explicit MotorControl(SerialPort::SharedPtr serial) : serial_(std::move(serial)) {}
  bool init() {
    if (reader_.joinable()) return false;
    reader_ = std::thread(&MotorControl::serial_read_loop, this);
    return true;
  }
  ~MotorControl() {
    stop_reader_ = true;
    if (reader_.joinable()) reader_.join();
  }
#endif
  void addMotor(Motor* motor) {
    std::lock_guard<std::mutex> lock(rx_mutex_);
    motors_.emplace(motor->GetSlaveId(), motor);
    if (motor->GetMasterId()) motors_.emplace(motor->GetMasterId(), motor);
  }
  void enable(const Motor& motor) {
    control_cmd(motor.GetSlaveId(), 0xFC);
    usleep(100000);
  }
  void refresh_motor_status(const Motor& motor) {
    const uint32_t id = motor.GetSlaveId();
    send(0x7FF, {uint8_t(id), uint8_t(id >> 8), 0xCC, 0, 0, 0, 0, 0});
  }
  static std::array<uint8_t, 8> encode_mit(Limits limits, float kp, float kd,
                                         float q, float dq, float effort) {
    if (!std::isfinite(kp) || !std::isfinite(kd) || kp < 0 || kp > 500 || kd < 0 || kd > 5)
      throw std::invalid_argument("MIT gains: Kp must be 0..500, Kd 0..5");
    const auto encode = [](float value, float lo, float hi, int bits) -> uint16_t {
      if (!std::isfinite(value) || value < lo || value > hi)
        throw std::invalid_argument("MIT value outside protocol range");
      return (value - lo) / (hi - lo) * ((1 << bits) - 1);
    };
    const auto p = encode(q, -limits.position, limits.position, 16);
    const auto v = encode(dq, -limits.velocity, limits.velocity, 12);
    const auto t = encode(effort, -limits.effort, limits.effort, 12);
    const auto k = encode(kp, 0, 500, 12), d = encode(kd, 0, 5, 12);
    return {uint8_t(p >> 8), uint8_t(p), uint8_t(v >> 4),
            uint8_t((v & 0xf) << 4 | k >> 8), uint8_t(k), uint8_t(d >> 4),
            uint8_t((d & 0xf) << 4 | t >> 8), uint8_t(t)};
  }
  void control_mit(const Motor& motor, float kp, float kd, float q, float dq, float effort) {
    send(motor.GetSlaveId(), encode_mit(motor.limits(), kp, kd, q, dq, effort));
  }
  // Capture encoder values, pending faults and RX diagnostics at one port boundary.
  RxStats take_feedback_snapshots(Motor* motors, FeedbackSnapshot* out, size_t count) {
    std::lock_guard<std::mutex> lock(rx_mutex_);
    for (size_t i = 0; i < count; ++i) out[i] = motors[i].take_feedback_snapshot();
    return port_status();
  }
  RxStats rx_stats() const {
    std::lock_guard<std::mutex> lock(rx_mutex_);
    return port_status();
  }
  void receive_feedback(uint32_t id, const uint8_t* data,
      std::chrono::steady_clock::time_point stamp = std::chrono::steady_clock::now()) {
    std::lock_guard<std::mutex> lock(rx_mutex_);
#ifdef USE_CAN_COMMUNICATION
    ++rx_stats_.frames;
    if (rx_stats_.backlog) stamp = {};
#endif
    decode_feedback(id, data, stamp);
  }
private:
  void decode_feedback(uint32_t id, const uint8_t* data, std::chrono::steady_clock::time_point stamp) {
    const auto found = motors_.find(id ? id : data[0] & 0x0f);
    if (found == motors_.end()) return;
    auto& motor = *found->second;
    const auto limits = motor.limits();
    const auto decode = [](uint16_t value, float range, int bits) {
      return float(value) / ((1 << bits) - 1) * (2 * range) - range;
    };
    motor.receive_data(
      decode(uint16_t(data[1]) << 8 | data[2], limits.position, 16),
      decode(uint16_t(data[3]) << 4 | data[4] >> 4, limits.velocity, 12),
      decode(uint16_t(data[4] & 0xf) << 8 | data[5], limits.effort, 12),
      data[0] >> 4, data[6], data[7], stamp);
  }
  // Call with rx_mutex_ held. Inbound telemetry can continue even when no
  // commands reach the bridge; only a successful write restores the TX side.
  RxStats port_status() const {
    auto status = rx_stats_;
    if (tx_failed_) {
      status.backlog = true;
      status.pending_bytes = -1;
    }
    return status;
  }
  void invalidate_port_samples() {
    for (const auto& [id, motor] : motors_) {
      if (id == motor->GetSlaveId()) motor->invalidate_feedback();
    }
#ifndef USE_CAN_COMMUNICATION
    partial_stamp_ = {};
#endif
  }
  void mark_transport_error(bool transmit = false) {
    std::lock_guard<std::mutex> lock(rx_mutex_);
    if (transmit) tx_failed_ = true;
    rx_stats_.pending_bytes = -1;
    rx_stats_.backlog = true;
    ++rx_stats_.io_errors;
    invalidate_port_samples();
  }
#ifndef USE_CAN_COMMUNICATION
  void serial_read_loop() {
    while (!stop_reader_) {
      const auto before_wait = std::chrono::steady_clock::now();
      const int ready = serial_->wait_readable(2);
      if (ready == -EINTR) continue;
      if (ready < 0) {
        mark_transport_error();
        // A disconnected tty signals HUP immediately on every poll.
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        continue;
      }
      std::lock_guard<std::mutex> lock(rx_mutex_);
      if (ready == 0) {
        if (!rx_stats_.backlog) last_empty_ = before_wait;
        continue;
      }
      drain_serial();
    }
  }
  void drain_serial() {
    const auto started = std::chrono::steady_clock::now();
    const bool was_behind = rx_stats_.backlog;
    const auto result = serial_->read_available([this](const uint8_t* bytes, size_t size) {
      parse_serial_bytes(bytes, size);
    });
    rx_stats_.pending_bytes = result.pending_bytes;
    rx_stats_.backlog = result.io_error || result.pending_bytes > 0;
    if (result.io_error) ++rx_stats_.io_errors;
    else if (rx_stats_.backlog) ++rx_stats_.budget_hits;
    if (rx_stats_.backlog || was_behind) {
      // Even the tail of an old queue can contain an old sample for only
      // one ID. Require a subsequent fresh reply from each individual ID.
      invalidate_port_samples();
    }
    if (!rx_stats_.backlog) last_empty_ = started;
  }
  void parse_serial_bytes(const uint8_t* bytes, size_t size) {
    while (size) {
      if (partial_size_ == 0) {
        const auto next = std::find(bytes, bytes + size, uint8_t{0xaa});
        rx_stats_.discarded_bytes += next - bytes;
        size -= next - bytes;
        bytes = next;
        if (!size) return;
        partial_stamp_ = last_empty_;
      }
      const size_t n = std::min(size, partial_.size() - partial_size_);
      std::memcpy(partial_.data() + partial_size_, bytes, n);
      bytes += n;
      size -= n;
      partial_size_ += n;
      if (partial_size_ < partial_.size()) return;

      ReceiveFrame frame{};
      std::memcpy(&frame, partial_.data(), sizeof(frame));
      if (frame.end != 0x55 || (frame.flags & 0x3f) != 8 ||
          (frame.command != 0x11 && frame.command != 0xee)) {
        // A false header can precede a real one inside this candidate.
        const auto next = std::find(partial_.begin() + 1, partial_.end(), uint8_t{0xaa});
        rx_stats_.discarded_bytes += next - partial_.begin();
        partial_size_ = partial_.end() - next;
        if (partial_size_) std::memmove(partial_.data(), &*next, partial_size_);
        continue;
      }
      ++rx_stats_.frames;
      partial_size_ = 0;
      const uint32_t id = frame.can_id;  // Packed wire member may be unaligned.
      if (frame.command == 0x11) decode_feedback(id, frame.data, partial_stamp_);
      else {
        const auto found = motors_.find(id);
        if (found != motors_.end()) found->second->receive_error(frame.data[0] >> 4);
      }
    }
  }
#endif
  void control_cmd(uint32_t id, uint8_t cmd) {
    send(id, {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, cmd});
  }
  void send(uint32_t id, const std::array<uint8_t, 8>& data) {
    try {
#ifdef USE_CAN_COMMUNICATION
      if (!socket_) throw std::runtime_error("Uninitialized CAN transport");
      socket_->sendFrame(id, data.data(), data.size());
#else
      SendFrame frame;
      frame.can_id = id;
      std::copy(data.begin(), data.end(), frame.data);
      if (serial_->send(reinterpret_cast<const uint8_t*>(&frame), sizeof(frame)) != sizeof(frame))
        throw std::runtime_error("Incomplete USB-CAN command write");
      if (!tx_failed_) return;  // Healthy serial writes never wait for encoding or RX locks.
#endif
      std::lock_guard<std::mutex> lock(rx_mutex_);
      if (tx_failed_) {
        invalidate_port_samples();
        tx_failed_ = false;
      }
#ifdef USE_CAN_COMMUNICATION
      rx_stats_.backlog = false;
      rx_stats_.pending_bytes = 0;
#endif
    } catch (const std::exception&) {
      mark_transport_error(true);
      throw;
    }
  }
  std::unordered_map<uint32_t, Motor*> motors_;
  mutable std::mutex rx_mutex_;
  RxStats rx_stats_;
  std::atomic<bool> tx_failed_{false};
#ifdef USE_CAN_COMMUNICATION
  std::string bus_;
  std::shared_ptr<SocketCAN> socket_;
#else
  SerialPort::SharedPtr serial_;
  std::atomic<bool> stop_reader_{false};
  std::thread reader_;
  std::array<uint8_t, sizeof(ReceiveFrame)> partial_{};
  size_t partial_size_ = 0;
  std::chrono::steady_clock::time_point last_empty_{}, partial_stamp_{};
#endif
};
}  // namespace robot_motor
