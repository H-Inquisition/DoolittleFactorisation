#include "lu.hpp"

#include <cerrno>
#include <climits>
#include <csignal>
#include <new>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

struct SharedData {
  std::span<const double> A;
  std::span<double> L;
  std::span<double> U;
  size_t dim;
  size_t process_count;
};

// Only the parent's ends of the two pipes are kept here.
struct Worker {
  pid_t pid;
  int command;
  int reply;
};

// Each blocking pipe has one writer and at most one outstanding index.
// A size_t fits in PIPE_BUF, so each command or reply is one atomic write.
bool send_step(int fd, size_t pivot_idx) {
  ssize_t bytes;
  do {
    bytes = write(fd, &pivot_idx, sizeof(pivot_idx));
  } while (bytes < 0 && errno == EINTR);
  return bytes == sizeof(pivot_idx);
}

ssize_t read_step(int fd, size_t& pivot_idx) {
  ssize_t bytes;
  do {
    bytes = read(fd, &pivot_idx, sizeof(pivot_idx));
  } while (bytes < 0 && errno == EINTR);
  return bytes;
}

int run_child(const SharedData& shared, size_t process_idx,
              int command, int reply) {
  while (true) {
    size_t pivot_idx;
    const ssize_t bytes = read_step(command, pivot_idx);
    if (bytes == 0) {
      return 0; // Parent closed the command pipe.
    }
    if (bytes != sizeof(pivot_idx) || pivot_idx >= shared.dim) {
      return 3;
    }

    compute_partition(shared.A, shared.L, shared.U, shared.dim, pivot_idx,
                      process_idx, shared.process_count);
    // Idle children also acknowledge the step.
    if (!send_step(reply, pivot_idx)) {
      return 3;
    }
  }
}

void close_pipes(std::span<const Worker> workers) {
  for (const auto& worker : workers) {
    close(worker.command);
    close(worker.reply);
  }
}

bool start_child(const SharedData& shared, std::vector<Worker>& workers) {
  int command[2], reply[2];
  if (pipe(command) == -1) {
    return false;
  }
  if (pipe(reply) == -1) {
    close(command[0]);
    close(command[1]);
    return false;
  }

  const pid_t pid = fork();
  if (pid == 0) {
    // Inherited write ends would prevent earlier children from seeing EOF.
    close_pipes(workers);
    close(command[1]);
    close(reply[0]);
    const size_t process_idx = workers.size() + 1;
    const int status = run_child(shared, process_idx, command[0], reply[1]);
    close(command[0]);
    close(reply[1]);
    _exit(status);
  }

  close(command[0]);
  close(reply[1]);
  if (pid == -1) {
    close(command[1]);
    close(reply[0]);
    return false;
  }
  workers.push_back({pid, command[1], reply[0]});
  return true;
}

int run_parent(const SharedData& shared, std::span<const Worker> workers) {
  for (size_t pivot_idx = 0; pivot_idx < shared.dim; ++pivot_idx) {
    if (compute_pivot(shared.A, shared.L, shared.U, shared.dim, pivot_idx)) {
      return 1;
    }

    for (const auto& worker : workers) {
      if (!send_step(worker.command, pivot_idx)) {
        return 3;
      }
    }
    compute_partition(shared.A, shared.L, shared.U, shared.dim, pivot_idx,
                      0, shared.process_count);

    // Every write to L and U for this step must precede the next pivot.
    for (const auto& worker : workers) {
      size_t completed;
      if (read_step(worker.reply, completed) != sizeof(completed) ||
          completed != pivot_idx) {
        return 3;
      }
    }
  }
  return 0;
}

} // namespace

int processes(std::span<const double> A,
              std::span<double> L, std::span<double> U,
              size_t dim, size_t process_count) {
  if (process_count == 0 || process_count >= INT_MAX ||
      dim == 0 || dim > A.size() / dim ||
      A.size() != dim * dim ||
      L.size() != A.size() || U.size() != A.size()) {
    return 2;
  }

  SharedData shared{A, L, U, dim, process_count};
  if (process_count == 1) {
    return run_parent(shared, {});
  }

  // The parent needs at least two open descriptors per child.
  const long fd_limit = sysconf(_SC_OPEN_MAX);
  if (fd_limit > 0 && process_count - 1 > static_cast<size_t>(fd_limit) / 2) {
    return 3;
  }
  std::vector<Worker> workers;
  try {
    workers.reserve(process_count - 1);
  } catch (const std::bad_alloc&) {
    return 3;
  }

  // Report a disconnected reader through EPIPE instead of killing the writer.
  struct sigaction ignore{}, previous{};
  ignore.sa_handler = SIG_IGN;
  sigemptyset(&ignore.sa_mask);
  if (sigaction(SIGPIPE, &ignore, &previous) == -1) {
    return 3;
  }

  int status = 0;
  while (workers.size() < process_count - 1) {
    if (!start_child(shared, workers)) {
      status = 3;
      break;
    }
  }
  if (status == 0) {
    status = run_parent(shared, workers);
  }

  // Release all children before waiting, including after a partial startup.
  close_pipes(workers);
  for (const auto& worker : workers) {
    int child_status;
    pid_t pid;
    do {
      pid = waitpid(worker.pid, &child_status, 0);
    } while (pid == -1 && errno == EINTR);
    if (pid == -1 || !WIFEXITED(child_status) ||
        WEXITSTATUS(child_status) != 0) {
      status = 3;
    }
  }
  if (sigaction(SIGPIPE, &previous, nullptr) == -1) {
    return 3;
  }
  return status;
}
