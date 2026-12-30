#ifndef SERIAL_PORT_H
#define SERIAL_PORT_H

#include <fcntl.h>
#include <poll.h>
#include <cerrno>
#include <cstdint>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <queue>
#include <string>
#include <mutex>
#include <stdexcept>

class SerialPort
{
public:
  using SharedPtr = std::shared_ptr<SerialPort>;

  SerialPort(std::string port, speed_t baudrate, int timeout_ms = 2)
  {
    set_timeout(timeout_ms);
    Init(port, baudrate);
  }

  ~SerialPort()
  {
    close(fd_);
  }

  ssize_t send(const uint8_t* data, size_t len)
  {
    std::lock_guard<std::mutex> lock(write_mutex_);
    if (incomplete_tx_frame_) return -1;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
    size_t done = 0;
    while (done < len) {
      const ssize_t n = ::write(fd_, data + done, len - done);
      if (n > 0) done += static_cast<size_t>(n);
      if (done == len) break;
      if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) break;
      const auto remaining = deadline - std::chrono::steady_clock::now();
      if (remaining <= decltype(remaining)::zero()) break;
      pollfd output{fd_, POLLOUT, 0};
      const auto ms = std::chrono::ceil<std::chrono::milliseconds>(remaining).count();
      const int ready = ::poll(&output, 1, static_cast<int>(ms));
      if (ready < 0 && errno == EINTR) continue;
      if (ready <= 0 || !(output.revents & POLLOUT)) break;
    }
    // A new header cannot follow a half-written MIT frame. After a partial
    // failure leave TX closed until the USB-CAN transport is reinitialized.
    incomplete_tx_frame_ = done != 0 && done < len;
    return static_cast<ssize_t>(done);
  }

  // Used by the sole RX consumer. Waiting for input never serializes writes.
  int wait_readable(int timeout_ms) const {
    pollfd input{fd_, POLLIN, 0};
    const int ready = ::poll(&input, 1, timeout_ms);
    if (ready < 0 && errno == EINTR) return -EINTR;
    if (ready < 0 || (input.revents & (POLLERR | POLLHUP | POLLNVAL))) return -EIO;
    return ready;
  }

  struct ReadResult {
    int pending_bytes = 0;
    bool io_error = false;
  };

  // Drains immediately available bytes. Each port has a single RX consumer.
  template <typename Consume>
  ReadResult read_available(Consume consume)
  {
    // Bound the work even if another producer floods this port. The next
    // receive resumes at exactly the next byte.
    constexpr size_t max_bytes = 2048;
    std::array<uint8_t, 512> chunk;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(500);
    size_t count = 0;
    do {
      const ssize_t n = ::read(fd_, chunk.data(), std::min(chunk.size(), max_bytes - count));
      if (n == 0 || (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))) return {};
      if (n > 0) {
        consume(chunk.data(), static_cast<size_t>(n));
        count += static_cast<size_t>(n);
      } else if (errno != EINTR) {
        return {-1, true};
      }
    } while (count < max_bytes && std::chrono::steady_clock::now() < deadline);

    int pending = 0;
    if (ioctl(fd_, FIONREAD, &pending) < 0) return {-1, true};
    return {pending, false};
  }

  ssize_t recv(uint8_t* data, size_t len)
  {
    std::lock_guard<std::mutex> lock(legacy_read_mutex_);
    FD_ZERO(&rSet_);
    FD_SET(fd_, &rSet_);
    ssize_t recv_len = 0;

    auto timeout = timeout_;  // select mutates its timeout; preserve it for the next read.
    switch (select(fd_ + 1, &rSet_, NULL, NULL, &timeout))
    {
    case -1: // error
      break;
    case 0: // timeout
      break;
    default:
      recv_len = ::read(fd_, data, len);
      break;
    }

    return recv_len;
  }

  bool recv(uint8_t* data, uint8_t head, ssize_t len)
  {
    ssize_t recv_len = this->recv(recv_buf.data(), len);
    std::lock_guard<std::mutex> lock(legacy_read_mutex_);
    for (int i = 0; i < recv_len; i++)
    {
      recv_queue.push(recv_buf[i]);
    }

    while (recv_queue.size() >= static_cast<size_t>(len))
    {
      if(recv_queue.front() != head)
      {
        recv_queue.pop();
        continue;
      }
      break;
    }

    if(recv_queue.size() < static_cast<size_t>(len)) return false;

    for(int i = 0; i < len; i++)
    {
      data[i] = recv_queue.front();
      recv_queue.pop();
    }
    return true;
  }

  void set_timeout(int timeout_ms)
  {
    timeout_.tv_sec = timeout_ms / 1000;
    timeout_.tv_usec = (timeout_ms % 1000) * 1000;
  }

private:
  void Init(std::string port, speed_t baudrate)
  {
    fd_ = open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0)
    {
      printf("Open serial port %s failed\n", port.c_str());
      throw std::runtime_error("Unable to open USB-CAN serial port: " + port);
    }

    struct termios option;
    memset(&option, 0, sizeof(option));
    if (tcgetattr(fd_, &option) < 0) { close(fd_); throw std::runtime_error("tcgetattr failed"); }

    option.c_oflag = 0;
    option.c_lflag = 0;
    option.c_iflag = 0;

    cfsetispeed(&option, baudrate);
    cfsetospeed(&option, baudrate);

    option.c_cflag &= ~CSIZE;
    option.c_cflag |= CS8; // 8
    option.c_cflag &= ~PARENB; // no parity
    option.c_iflag &= ~INPCK; // no parity
    option.c_cflag &= ~CSTOPB; // 1 stop bit

    option.c_cc[VTIME] = 0;
    option.c_cc[VMIN] = 0;
    option.c_lflag |= CBAUDEX;

    tcflush(fd_, TCIFLUSH);
    if (tcsetattr(fd_, TCSANOW, &option) < 0) { close(fd_); throw std::runtime_error("tcsetattr failed"); }
  }

  int fd_;
	fd_set rSet_;
  timeval timeout_;

  std::queue<uint8_t> recv_queue;
  std::array<uint8_t, 1024> recv_buf;
  std::mutex write_mutex_, legacy_read_mutex_;
  bool incomplete_tx_frame_ = false;
};

#endif // SERIAL_PORT_H
