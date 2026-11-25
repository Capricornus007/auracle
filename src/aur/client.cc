// SPDX-License-Identifier: MIT
// 六最零血統移植 2026-11-25：sd-event → libevent（event_base）。
// 原版的事件循環心臟是 systemd 的 sd-event（41 處引用），本版全部換成 libevent：
//   sd_event_add_io    → event_new(EV_READ|EV_WRITE|EV_PERSIST) + curl_multi_assign
//   sd_event_add_time  → evtimer（非持久，每次重掛）
//   sd_event_add_signal→ evsignal_new（SIGINT 取消 / SIGCHLD 收割 git 子進程）
//   sd_event_add_defer → event_base_once
//   sd_event_add_child → SIGCHLD + waitpid 迴圈（libevent 無 child watcher）
// 行為語義與原版一致：Ctrl-C 取消在途工作、git clone 異步收割、curl multi 集成。
#include "aur/client.hh"

#include <curl/curl.h>
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

#include <event2/event.h>

#include <filesystem>
#include <fstream>
#include <map>
#include <print>
#include <string_view>
#include <variant>

#include "absl/container/flat_hash_set.h"
#include "absl/functional/overload.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/strip.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"

namespace fs = std::filesystem;

namespace aur {

class ClientImpl;

namespace {

std::string_view GetEnv(const char* name) {
  const auto* value = getenv(name);
  return value ? std::string_view(value) : std::string_view();
}

absl::Status StatusFromCurlHandle(CURL* curl) {
  long http_status;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_status);

  // Most statuses don't need to be specially handled, but some should be
  // classified and/or given a more descriptive message.
  switch (http_status) {
    case 200:
      return absl::OkStatus();
    case 404:
      // Raw requests might result in 404s. Let clients distinguish between this
      // error and others.
      return absl::NotFoundError("Not Found");
    case 429:
      return absl::ResourceExhaustedError(
          "Too many requests: the AUR has throttled your IP.");
  }

  return absl::InternalError(absl::StrCat("HTTP ", http_status));
}

class ResponseHandler {
 public:
  explicit ResponseHandler(ClientImpl* client) : client_(client) {}
  virtual ~ResponseHandler() = default;

  ResponseHandler(const ResponseHandler&) = delete;
  ResponseHandler& operator=(const ResponseHandler&) = delete;

  ResponseHandler(ResponseHandler&&) = default;
  ResponseHandler& operator=(ResponseHandler&&) = default;

  static size_t BodyCallback(char* ptr, size_t size, size_t nmemb,
                             void* userdata) {
    auto* handler = static_cast<ResponseHandler*>(userdata);

    handler->body.append(ptr, size * nmemb);
    return size * nmemb;
  }

  static int DebugCallback(CURL*, curl_infotype type, char* data, size_t size,
                           void* userdata) {
    auto* stream = static_cast<std::ofstream*>(userdata);

    if (type != CURLINFO_HEADER_OUT) {
      return 0;
    }

    stream->write(data, size);
    return 0;
  }

  int Finalize(absl::Status status) {
    int r = RunCallback(std::move(status));
    delete this;
    return r;
  }

  ClientImpl* client() const { return client_; }

  std::string body;
  std::array<char, CURL_ERROR_SIZE> error_buffer = {};

 private:
  virtual int RunCallback(absl::Status status) = 0;

  ClientImpl* client_;
};

template <typename ResponseT>
class TypedResponseHandler : public ResponseHandler {
 public:
  using CallbackType = Client::ResponseCallback<ResponseT>;

  TypedResponseHandler(ClientImpl* client, CallbackType callback)
      : ResponseHandler(client), callback_(std::move(callback)) {}

 protected:
  int RunCallback(absl::Status status) override {
    if (status.ok()) {
      return std::move(callback_)(ResponseT::Parse(std::move(body)));
    }

    return std::move(callback_)(std::move(status));
  }

 private:
  CallbackType callback_;
};

using RpcResponseHandler = TypedResponseHandler<RpcResponse>;
using RawResponseHandler = TypedResponseHandler<RawResponse>;

class CloneResponseHandler : public TypedResponseHandler<CloneResponse> {
 public:
  CloneResponseHandler(ClientImpl* client,
                       Client::CloneResponseCallback callback,
                       std::string_view operation)
      : TypedResponseHandler(client, std::move(callback)) {
    body = operation;
  }
};

}  // namespace

class ClientImpl : public Client {
 public:
  explicit ClientImpl(Client::Options options = Options());
  ~ClientImpl() override;

  ClientImpl(const ClientImpl&) = delete;
  ClientImpl& operator=(const ClientImpl&) = delete;

  ClientImpl(ClientImpl&&) = default;
  ClientImpl& operator=(ClientImpl&&) = default;

  void QueueRpcRequest(const RpcRequest& request,
                       RpcResponseCallback callback) override;

  void QueueRawRequest(const HttpRequest& request,
                       RawResponseCallback callback) override;

  void QueueCloneRequest(const CloneRequest& request,
                         CloneResponseCallback callback) override;

  // Wait for all pending requests to complete. Returns non-zero if any request
  // failed or was cancelled by a callback.
  int Wait() override;

 private:
  // 在途請求：curl 句柄（HTTP）或 git 子進程 pid（clone）。
  using ActiveRequests =
      absl::flat_hash_set<std::variant<CURL*, pid_t>>;

  template <typename ResponseHandlerType>
  void QueueHttpRequest(const HttpRequest& request,
                        ResponseHandlerType::CallbackType callback);

  int FinishRequest(CURL* curl, CURLcode result, bool dispatch_callback);
  int FinishRequest(pid_t pid);

  int CheckFinished();
  void CancelAll();
  void Cancel(const ActiveRequests::value_type& request);

  enum class DebugLevel {
    // No debugging.
    NONE,

    // Enable Curl's verbose output to stderr
    VERBOSE_STDERR,

    // Enable Curl debug handler, write outbound requests made to a file
    REQUESTS,
  };

  static int SocketCallback(CURLM* curl, curl_socket_t s, int action,
                            void* userdata, void* socketptr);
  int DispatchSocketCallback(curl_socket_t s, int action, struct event* io);

  static int TimerCallback(CURLM* curl, long timeout_ms, void* userdata);
  int DispatchTimerCallback(long timeout_ms);

  static void OnCurlIO(evutil_socket_t fd, short events, void* userdata);
  static void OnCurlTimer(evutil_socket_t, short, void* userdata);
  static void OnSigchld(evutil_socket_t, short, void* userdata);
  static void OnCancel(evutil_socket_t, short, void* userdata);
  static void OnSigint(evutil_socket_t, short, void* userdata);

  Options options_;

  CURLM* curl_multi_;
  ActiveRequests active_requests_;

  // git 子進程收割表：pid → handler（SIGCHLD 統一 waitpid 後分發）。
  std::map<pid_t, CloneResponseHandler*> child_handlers_;

  event_base* base_ = nullptr;
  struct event* timer_ = nullptr;
  struct event* sigint_ = nullptr;
  struct event* sigchld_ = nullptr;
  bool cancelled_ = false;

  DebugLevel debug_level_ = DebugLevel::NONE;
  std::ofstream debug_stream_;
};

ClientImpl::ClientImpl(Options options) : options_(std::move(options)) {
  curl_global_init(CURL_GLOBAL_SSL);
  curl_multi_ = curl_multi_init();

  curl_multi_setopt(curl_multi_, CURLMOPT_PIPELINING, CURLPIPE_MULTIPLEX);
  curl_multi_setopt(curl_multi_, CURLMOPT_MAX_TOTAL_CONNECTIONS, 5L);

  curl_multi_setopt(curl_multi_, CURLMOPT_SOCKETFUNCTION,
                    &ClientImpl::SocketCallback);
  curl_multi_setopt(curl_multi_, CURLMOPT_SOCKETDATA, this);

  curl_multi_setopt(curl_multi_, CURLMOPT_TIMERFUNCTION,
                    &ClientImpl::TimerCallback);
  curl_multi_setopt(curl_multi_, CURLMOPT_TIMERDATA, this);

  base_ = event_base_new();

  // libevent 用 sigaction + self-pipe 收信號，不需要（也不能）先遮蔽信號：
  // 原版遮蔽 SIGINT/SIGCHLD 是為了讓 sd-event 的 signalfd 接手，本版直接交給
  // evsignal。Ctrl-C 取消在途工作的語義不變。
  sigint_ = evsignal_new(base_, SIGINT, &ClientImpl::OnSigint, this);
  event_add(sigint_, nullptr);

  sigchld_ = evsignal_new(base_, SIGCHLD, &ClientImpl::OnSigchld, this);
  event_add(sigchld_, nullptr);

  std::string_view debug = GetEnv("AURACLE_DEBUG");
  if (absl::ConsumePrefix(&debug, "requests:")) {
    debug_level_ = DebugLevel::REQUESTS;
    debug_stream_.open(std::string(debug), std::ofstream::trunc);
  } else if (!debug.empty()) {
    debug_level_ = DebugLevel::VERBOSE_STDERR;
  }
}

ClientImpl::~ClientImpl() {
  curl_multi_cleanup(curl_multi_);
  curl_global_cleanup();

  if (timer_ != nullptr) {
    event_free(timer_);
  }
  event_free(sigint_);
  event_free(sigchld_);
  event_base_free(base_);

  if (debug_stream_.is_open()) {
    debug_stream_.close();
  }
}

void ClientImpl::Cancel(const ActiveRequests::value_type& request) {
  std::visit(absl::Overload{[this](CURL* curl) {
                              FinishRequest(curl, CURLE_ABORTED_BY_CALLBACK,
                                            /*dispatch_callback=*/false);
                            },
                            [this](pid_t pid) {
                              // 給 git 機會自己退出：SIGTERM 後由 OnSigchld 的
                              // waitpid 正常收割（與原版 sd_event 的語義一致）。
                              if (kill(pid, SIGTERM) == 0) {
                                return;
                              }

                              FinishRequest(pid);
                            }},
             request);
}

void ClientImpl::OnCancel(evutil_socket_t, short, void* userdata) {
  auto* client = static_cast<ClientImpl*>(userdata);

  // Cancel() no longer always removes an entry synchronously (a SIGTERM'd
  // git child is reaped asynchronously via OnSigchld), so walk a snapshot
  // rather than draining active_requests_ in place.
  ActiveRequests snapshot = client->active_requests_;
  for (const auto& request : snapshot) {
    client->Cancel(request);
  }
}

void ClientImpl::CancelAll() {
  if (cancelled_) {
    return;
  }

  cancelled_ = true;

  // sd_event_add_defer 的等價物：下一輪循環迭代時觸發。
  event_base_once(base_, -1, 0, &ClientImpl::OnCancel, this, nullptr);
}

void ClientImpl::OnSigint(evutil_socket_t, short, void* userdata) {
  static_cast<ClientImpl*>(userdata)->CancelAll();
}

// static
int ClientImpl::SocketCallback(CURLM*, curl_socket_t s, int action,
                               void* userdata, void* sockptr) {
  auto* client = static_cast<ClientImpl*>(userdata);
  auto* io = static_cast<struct event*>(sockptr);
  return client->DispatchSocketCallback(s, action, io);
}

int ClientImpl::DispatchSocketCallback(curl_socket_t s, int action,
                                       struct event* io) {
  if (action == CURL_POLL_REMOVE) {
    if (io != nullptr) {
      event_free(io);
    }

    // Don't call CheckFinished() here: this callback runs from inside
    // curl_multi_socket_action(), and CheckFinished() may run a completion
    // callback that queues a new request via curl_multi_add_handle(). Calling
    // back into the multi API while still inside curl's own call stack is
    // recursive use that libcurl rejects (CURLM_RECURSIVE_API_CALL as of
    // 8.22.0). OnCurlIO()/OnCurlTimer() already call CheckFinished() right
    // after curl_multi_socket_action() returns, so finished transfers are
    // picked up there instead, safely outside of curl's callback stack.
    return 0;
  }

  short events = 0;
  if (action & CURL_CSELECT_IN) {
    events |= EV_READ;
  }
  if (action & CURL_CSELECT_OUT) {
    events |= EV_WRITE;
  }

  if (io != nullptr) {
    // 事件類型變了（libevent 需 del → assign → add 重掛）。
    event_del(io);
    event_assign(io, base_, s, events | EV_PERSIST, &ClientImpl::OnCurlIO,
                 this);
    event_add(io, nullptr);
  } else {
    io = event_new(base_, s, events | EV_PERSIST, &ClientImpl::OnCurlIO, this);
    if (io == nullptr || event_add(io, nullptr) != 0) {
      return -1;
    }

    if (curl_multi_assign(curl_multi_, s, io) != CURLM_OK) {
      return -1;
    }
  }

  return 0;
}

void ClientImpl::OnCurlIO(evutil_socket_t fd, short events, void* userdata) {
  auto* client = static_cast<ClientImpl*>(userdata);

  int action = 0;
  if (events & EV_READ) {
    action |= CURL_CSELECT_IN;
  }
  if (events & EV_WRITE) {
    action |= CURL_CSELECT_OUT;
  }

  int unused;
  if (curl_multi_socket_action(client->curl_multi_, static_cast<curl_socket_t>(fd),
                               action, &unused) != CURLM_OK) {
    return;
  }

  client->CheckFinished();
}

void ClientImpl::OnCurlTimer(evutil_socket_t, short, void* userdata) {
  auto* client = static_cast<ClientImpl*>(userdata);

  int unused;
  if (curl_multi_socket_action(client->curl_multi_, CURL_SOCKET_TIMEOUT, 0,
                               &unused) != CURLM_OK) {
    return;
  }

  client->CheckFinished();
}

// static
int ClientImpl::TimerCallback(CURLM*, long timeout_ms, void* userdata) {
  auto* client = static_cast<ClientImpl*>(userdata);
  return client->DispatchTimerCallback(timeout_ms);
}

int ClientImpl::DispatchTimerCallback(long timeout_ms) {
  if (timeout_ms < 0) {
    if (timer_ != nullptr) {
      event_del(timer_);
    }

    return 0;
  }

  struct timeval tv {
    timeout_ms / 1000, (timeout_ms % 1000) * 1000
  };

  if (timer_ != nullptr) {
    event_del(timer_);
    event_add(timer_, &tv);
  } else {
    timer_ = event_new(base_, -1, 0, &ClientImpl::OnCurlTimer, this);
    if (timer_ == nullptr || event_add(timer_, &tv) != 0) {
      return -1;
    }
  }

  return 0;
}

int ClientImpl::FinishRequest(CURL* curl, CURLcode result,
                              bool dispatch_callback) {
  ResponseHandler* handler;
  curl_easy_getinfo(curl, CURLINFO_PRIVATE, &handler);

  int r = 0;
  if (dispatch_callback) {
    absl::Status status =
        result == CURLE_OK ? StatusFromCurlHandle(curl)
                           : absl::UnknownError(handler->error_buffer.data());

    r = handler->Finalize(std::move(status));
  } else {
    delete handler;
  }

  active_requests_.erase(curl);
  curl_multi_remove_handle(curl_multi_, curl);
  curl_easy_cleanup(curl);

  return r;
}

int ClientImpl::FinishRequest(pid_t pid) {
  active_requests_.erase(pid);
  child_handlers_.erase(pid);
  return 0;
}

int ClientImpl::CheckFinished() {
  int unused;

  int r = 0;
  while (true) {
    auto* msg = curl_multi_info_read(curl_multi_, &unused);
    if (msg == nullptr || msg->msg != CURLMSG_DONE) {
      break;
    }

    r = FinishRequest(msg->easy_handle, msg->data.result,
                      /* dispatch_callback = */ true);
    if (r < 0) {
      CancelAll();
      break;
    }
  }

  return r;
}

int ClientImpl::Wait() {
  cancelled_ = false;

  while (!active_requests_.empty()) {
    // 與原版 sd_event_run(event_, 10000) 語義對齊：最多等 10 秒醒一次，
    // 防止任何邊界情況下無事件可等時空轉。
    struct timeval tv {
      10, 0
    };
    event_base_loopexit(base_, &tv);
    event_base_loop(base_, EVLOOP_ONCE);
  }

  return cancelled_ ? -ECANCELED : 0;
}

template <typename ResponseHandlerType>
void ClientImpl::QueueHttpRequest(const HttpRequest& request,
                                  ResponseHandlerType::CallbackType callback) {
  auto* curl = curl_easy_init();
  auto* handler = new ResponseHandlerType(this, std::move(callback));

  using RH = ResponseHandler;
  curl_easy_setopt(
      curl, CURLOPT_URL,
      request.Url(options_.proxy.value_or(options_.baseurl)).c_str());
  curl_easy_setopt(curl, CURLOPT_HTTP_VERSION, CURL_HTTP_VERSION_2);
  curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
  curl_easy_setopt(curl, CURLOPT_USERAGENT, options_.useragent.c_str());
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, &RH::BodyCallback);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, handler);
  curl_easy_setopt(curl, CURLOPT_PRIVATE, handler);
  curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, handler->error_buffer.data());

  if (request.command() == RpcRequest::Command::POST) {
    curl_easy_setopt(curl, CURLOPT_COPYPOSTFIELDS, request.Payload().c_str());
  }

  switch (debug_level_) {
    case DebugLevel::NONE:
      break;
    case DebugLevel::REQUESTS:
      curl_easy_setopt(curl, CURLOPT_DEBUGFUNCTION, &RH::DebugCallback);
      curl_easy_setopt(curl, CURLOPT_DEBUGDATA, &debug_stream_);
      [[fallthrough]];
    case DebugLevel::VERBOSE_STDERR:
      curl_easy_setopt(curl, CURLOPT_VERBOSE, 1L);
      break;
  }

  curl_multi_add_handle(curl_multi_, curl);
  active_requests_.emplace(curl);
}

// static
void ClientImpl::OnSigchld(evutil_socket_t, short, void* userdata) {
  auto* client = static_cast<ClientImpl*>(userdata);

  // 收割所有已退出的子進程；tracked 的（git clone）分發完成回調，
  // 未 tracked 的（理論上不該有）靜默收割防殭屍。
  int status = 0;
  while (true) {
    pid_t pid = waitpid(-1, &status, WNOHANG);
    if (pid <= 0) {
      break;
    }

    auto it = client->child_handlers_.find(pid);
    if (it == client->child_handlers_.end()) {
      continue;
    }

    auto* handler = it->second;
    client->FinishRequest(pid);

    // 對齊原版 sd_event_add_child 的 siginfo_t.si_status 語義：
    // 正常退出取 WEXITSTATUS；被信號殺死取 WTERMSIG（15 = SIGTERM → cancelled）。
    int exit_status = WIFEXITED(status)   ? WEXITSTATUS(status)
                    : WIFSIGNALED(status) ? WTERMSIG(status)
                                          : -1;

    absl::Status s;
    switch (exit_status) {
      case 0:
        break;
      case 15:
        s = absl::CancelledError("cancelled");
        break;
      default:
        s = absl::InternalError(absl::StrCat(
            "git exited with unexpected exit status ", exit_status));
    }

    handler->Finalize(std::move(s));
  }
}

void ClientImpl::QueueCloneRequest(const CloneRequest& request,
                                   CloneResponseCallback callback) {
  const bool update = fs::exists(fs::path(request.reponame()) / ".git");

  auto* handler = new CloneResponseHandler(this, std::move(callback),
                                           update ? "update" : "clone");

  int pid = fork();
  if (pid < 0) {
    handler->Finalize(absl::InternalError(
        absl::StrCat("failed to fork new process for git: ", strerror(errno))));
    return;
  }

  const auto url = request.Url(options_.baseurl);
  if (pid == 0) {
    if (update) {
      auto cmd = std::to_array<const char*>({
          // clang-format off
        "git (auracle)",
        "-C",
        request.reponame().c_str(),
        "pull",
        "--quiet",
        "--rebase",
        "--autostash",
        "--ff-only",
        nullptr,
      });
      // clang-format on
      execvp("git", const_cast<char* const*>(cmd.data()));
    } else {
      // clang-format off
      auto cmd = std::to_array<const char*>({
        "git (auracle)",
        "clone",
        "--quiet",
        url.c_str(),
        nullptr,
      });
      // clang-format on
      execvp("git", const_cast<char* const*>(cmd.data()));
    }

    _exit(127);
  }

  child_handlers_.emplace(pid, handler);
  active_requests_.emplace(pid);
}

void ClientImpl::QueueRawRequest(const HttpRequest& request,
                                 RawResponseCallback callback) {
  QueueHttpRequest<RawResponseHandler>(request, std::move(callback));
}

void ClientImpl::QueueRpcRequest(const RpcRequest& request,
                                 RpcResponseCallback callback) {
  QueueHttpRequest<RpcResponseHandler>(request, std::move(callback));
}

std::unique_ptr<Client> Client::New(Client::Options options) {
  return std::make_unique<ClientImpl>(std::move(options));
}

}  // namespace aur

/* vim: set et ts=2 sw=2: */
