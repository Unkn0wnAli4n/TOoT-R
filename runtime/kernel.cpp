// Native implementation of the Horizon system calls the SDK's own code uses for threads,
// synchronization, time and memory. Guest threads are host threads; waiting uses one kernel lock
// and per-thread condition variables. Service IPC is deliberately absent: SDK service APIs are
// replaced at the nn:: level (see native/), so SendSyncRequest reaching here is a missing override.

#ifdef __linux__
#include <sys/prctl.h>
#include <sys/resource.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <cerrno>
#include <cstdarg>
#include <set>
#include <pthread.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <cstring>
#include <mutex>
#include <thread>

#include "logfile.h"
#include <unordered_map>

#ifndef _WIN32
#include <unistd.h>
#endif

#include "kernel.h"

extern "C" __attribute__((weak)) unsigned long long AudioUpdateCount(); // native/audio.cpp (hang diagnosis; absent in tests)
namespace rt {
void (*g_window_pump)() = nullptr;
std::thread::id g_window_thread{};
namespace {

constexpr u32 ResultSuccess = 0;
constexpr u32 ResultTimedOut = 0xEA01;
constexpr u32 ResultInvalidState = 0xFA01;
constexpr u32 ResultInvalidHandle = 0xE401;
constexpr u32 ResultCancelled = 0xEC01;
constexpr u32 ResultNotFound = 0xF201;
constexpr u32 ResultInvalidSize = 0xCA01;
constexpr u32 ResultInvalidAddress = 0xCC01;
constexpr u32 ResultOutOfResource = 0xCE01;
constexpr u32 ResultInvalidCurrentMemory = 0xD401;
constexpr u32 ResultInvalidMemoryRegion = 0xDC01;
constexpr u32 HandleWaitMask = 0x40000000;
constexpr u32 CurrentThreadHandle = 0xFFFF8000;
constexpr u32 CurrentProcessHandle = 0xFFFF8001;

std::mutex k_lock;

struct KEvent : KObject {
    bool signaled = false;
    bool Signaled() const override { return signaled; }
};

// A thread that waits sleeps on its own word. On Linux that is the word itself (a futex): the game's job threads go to
// sleep and are woken some 800 times a frame between them, and through a condition variable each of those was the
// variable's own bookkeeping and, for the thread woken, a second sleep on the kernel's lock its waker still held.
// Elsewhere a condition variable, as before.
struct Waiter {
#ifndef __linux__
    std::condition_variable cv;
#endif
    std::atomic<u32> woken{0}; // (set under the kernel's lock; read without it by the thread that waits)
    void Wake() {
        woken.store(1, std::memory_order_seq_cst);
#ifdef __linux__
        syscall(SYS_futex, reinterpret_cast<u32*>(&woken), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0); // (the address only: the waiter may be gone already)
#else
        cv.notify_one();
#endif
    }
    // (hang report) who waits, from where, since when
    KThread* thread = nullptr; u64 lr = 0; std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
    s32 count = -1; u32 handles[4]{};
};

std::unordered_map<u32, std::shared_ptr<KObject>> handles;
u32 next_handle = 0x100;
std::atomic<u64> next_thread_id{0x50};

u32 AddHandle(std::shared_ptr<KObject> obj) {
    const u32 h = next_handle;
    next_handle += 1;
    handles[h] = std::move(obj);
    return h;
}

thread_local KThread* current_thread = nullptr;

KThread* CurrentThread() { return current_thread; }

std::shared_ptr<KObject> GetObject(u32 handle) {
    if (handle == CurrentThreadHandle && current_thread) {
        auto it = handles.find(current_thread->handle);
        return it == handles.end() ? nullptr : it->second;
    }
    auto it = handles.find(handle);
    return it == handles.end() ? nullptr : it->second;
}

using Clock = std::chrono::steady_clock;
Clock::time_point Deadline(s64 timeout_ns) {
    if (timeout_ns < 0) return Clock::time_point::max();
    return Clock::now() + std::chrono::nanoseconds(timeout_ns);
}

// Waits until the thread's Waiter is woken (k_lock held on entry). Returns false on timeout, with the lock held.
// Woken, it returns true: with the lock held, or - `relock` false, on Linux - without it, for the waits that have
// nothing left to do under it (their waker took them out of every queue before it woke them).
// The window's thread (the guest main thread) pumps window events while it waits: during long
// loads it otherwise blocked for seconds and the desktop reported the game as not responding.
bool Block(std::unique_lock<std::mutex>& lock, Waiter& w, Clock::time_point deadline, [[maybe_unused]] bool relock = true) {
    const bool pump = g_window_pump && std::this_thread::get_id() == g_window_thread;
    // Most of the game's waits are its job threads' hand-offs and end within a fraction of a millisecond. Sleeping
    // through one costs a futex call on each side and ~50 us before the woken thread runs again, and the main thread
    // makes ~17 such waits a frame in a busy place. So a wait first watches for its wake-up for a short while without
    // the kernel's lock, and sleeps only if none came. OOT_WAIT_SPIN_US (0: sleep at once).
    static std::atomic<long>& spin_knob = Knob("block_spin_us", std::getenv("OOT_WAIT_SPIN_US") ? std::atol(std::getenv("OOT_WAIT_SPIN_US")) : 0L);
    const long spin_us = pump ? 0 : spin_knob.load(std::memory_order_relaxed);
#ifdef __linux__
    lock.unlock();
    if (spin_us > 0) {
        const auto until = std::min(deadline, Clock::now() + std::chrono::microseconds(spin_us));
        for (;;) {
            for (int i = 0; i < 24 && !w.woken.load(std::memory_order_acquire); ++i) __builtin_ia32_pause();
            if (w.woken.load(std::memory_order_acquire) || Clock::now() >= until) break;
        }
    }
    bool timed_out = false;
    while (!w.woken.load(std::memory_order_acquire)) {
        if (!pump && deadline == Clock::time_point::max()) {
            syscall(SYS_futex, reinterpret_cast<u32*>(&w.woken), FUTEX_WAIT_PRIVATE, 0, nullptr, nullptr, 0);
            continue;
        }
        const auto now = Clock::now();
        if (now >= deadline) { timed_out = true; break; }
        const auto slice = pump ? std::min(deadline, now + std::chrono::milliseconds(50)) : deadline;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(slice - now).count();
        timespec ts{(time_t)(ns / 1000000000), (long)(ns % 1000000000)};
        const long r = syscall(SYS_futex, reinterpret_cast<u32*>(&w.woken), FUTEX_WAIT_PRIVATE, 0, &ts, nullptr, 0);
        if (pump && r != 0 && errno == ETIMEDOUT && slice != deadline && !w.woken.load(std::memory_order_acquire)) g_window_pump();
    }
    if (timed_out) { lock.lock(); return w.woken.load(std::memory_order_acquire) != 0; } // (woken while the time ran out: woken)
    if (relock) lock.lock();
    return true;
#else
    if (pump) {
        while (!w.woken) {
            const auto slice = std::min(deadline, Clock::now() + std::chrono::milliseconds(50));
            if (w.cv.wait_until(lock, slice) == std::cv_status::timeout && !w.woken) {
                if (Clock::now() >= deadline) return false;
                lock.unlock(); g_window_pump(); lock.lock();
            }
        }
        return true;
    }
    if (spin_us > 0 && !w.woken.load(std::memory_order_relaxed)) {
        lock.unlock();
        const auto until = std::min(deadline, Clock::now() + std::chrono::microseconds(spin_us));
        for (;;) {
            for (int i = 0; i < 24 && !w.woken.load(std::memory_order_acquire); ++i) __builtin_ia32_pause();
            if (w.woken.load(std::memory_order_acquire) || Clock::now() >= until) break;
        }
        lock.lock();
    }
    while (!w.woken) {
        if (deadline == Clock::time_point::max()) {
            w.cv.wait(lock);
        } else if (w.cv.wait_until(lock, deadline) == std::cv_status::timeout && !w.woken) {
            return false;
        }
    }
    return true;
#endif
}

// ---- synchronization objects (WaitSynchronization) --------------------------------------------
std::list<Waiter*> sync_waiters;
void NotifySync() {
    for (Waiter* w : sync_waiters) {
        w->Wake();
    }
}

// ---- mutexes and condition variables (ArbitrateLock / WaitProcessWideKeyAtomic) --------------
struct LockWaiter {
    u64 addr;
    u32 tag;
    Waiter* w;
};
std::list<LockWaiter> lock_waiters;
// How many threads are queued for a mutex here, or about to be: raised before the mutex word is looked at, so that an
// unlock made without the kernel's lock (FastUnlock) and a thread queueing at the same moment cannot both miss each
// other - the unlock writes the word and then reads this, the queueing thread raises this and then reads the word.
std::atomic<u32> lock_waiter_count{0};
struct KeyWaiter {
    u64 key;
    u64 addr;
    u32 tag;
    Waiter* w;
};
std::list<KeyWaiter> key_waiters;

u32* U32At(u64 addr) { return reinterpret_cast<u32*>(addr); }

// Hands the mutex at addr to its next waiter, or clears it. k_lock held.
void ReleaseMutex(u64 addr) {
    auto it = std::find_if(lock_waiters.begin(), lock_waiters.end(), [&](auto& lw) { return lw.addr == addr; });
    if (it == lock_waiters.end()) {
        __atomic_store_n(U32At(addr), 0u, __ATOMIC_SEQ_CST);
        return;
    }
    const LockWaiter next = *it;
    lock_waiters.erase(it); lock_waiter_count.fetch_sub(1, std::memory_order_seq_cst);
    const bool more = std::any_of(lock_waiters.begin(), lock_waiters.end(), [&](auto& lw) { return lw.addr == addr; });
    __atomic_store_n(U32At(addr), next.tag | (more ? HandleWaitMask : 0), __ATOMIC_SEQ_CST);
    next.w->Wake();
}

// Gives the mutex at addr to `tag` if free, else queues it as a lock waiter. k_lock held.
// Returns true if acquired immediately.
bool AcquireOrQueue(u64 addr, u32 tag, Waiter* w) {
    // One atomic update, as the console kernel does: guest code releases the mutex in user mode
    // without the kernel lock, and a release between a failed acquire and setting the waiter
    // bit left "no owner, waiters" (0x40000000) that no unlock ever cleared (boot hangs).
    lock_waiter_count.fetch_add(1, std::memory_order_seq_cst);
    u32 value = __atomic_load_n(U32At(addr), __ATOMIC_SEQ_CST);
    for (;;) {
        const u32 next = value == 0 ? tag : (value | HandleWaitMask);
        if (__atomic_compare_exchange_n(U32At(addr), &value, next, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) break;
    }
    if (value == 0) { lock_waiter_count.fetch_sub(1, std::memory_order_seq_cst); return true; }
    lock_waiters.push_back({addr, tag, w});
    return false;
}

// A mutex that was released without the kernel's lock while threads were queued for it here: its first waiter gets
// it if it is still free, else its holder is marked to come to the kernel when it unlocks. k_lock held.
void Rearbitrate(u64 addr) {
    for (;;) {
        auto it = std::find_if(lock_waiters.begin(), lock_waiters.end(), [&](auto& lw) { return lw.addr == addr; });
        if (it == lock_waiters.end()) return;
        u32 value = __atomic_load_n(U32At(addr), __ATOMIC_SEQ_CST);
        if (value == 0) {
            const bool more = std::any_of(std::next(it), lock_waiters.end(), [&](auto& lw) { return lw.addr == addr; });
            if (!__atomic_compare_exchange_n(U32At(addr), &value, it->tag | (more ? HandleWaitMask : 0), false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) continue;
            Waiter* w = it->w;
            lock_waiters.erase(it); lock_waiter_count.fetch_sub(1, std::memory_order_seq_cst);
            w->Wake();
            return;
        }
        if (value & HandleWaitMask) return;
        if (__atomic_compare_exchange_n(U32At(addr), &value, value | HandleWaitMask, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return;
    }
}

// The game's job threads share one queue under one mutex that is held for about a microsecond and taken thousands
// of times a frame, by six threads at once. Queueing here for it meant sleeping, and being handed the mutex in turn
// by an unlock that came through the kernel's lock: 23 us for each of ~600 contended acquisitions a frame, a third
// of the main thread's and of each of those workers' time (the Market). With OOT_LOCK_SPIN_US=<us> a contended lock
// first watches the word that long for the holder to let go, and an unlock with nobody queued here writes the word
// free without the kernel's lock: whoever sees it first takes it in the game's own code. At 40 the time those
// threads stand in the lock call falls from 189 ms to 14 ms in every 100 ms. Off unless asked for: no gain while a frame waits for the renderer's executor.
long LockSpinUs() {
    static std::atomic<long>& us = Knob("lock_spin_us", [] { const char* e = std::getenv("OOT_LOCK_SPIN_US"); return e ? std::atol(e) : 0L; }());
    return us.load(std::memory_order_relaxed);
}
// Returns true when the mutex was released here (nobody was queued for it).
bool FastUnlock(u64 addr) {
    if (LockSpinUs() <= 0 || lock_waiter_count.load(std::memory_order_seq_cst) != 0) return false;
    __atomic_store_n(U32At(addr), 0u, __ATOMIC_SEQ_CST);
    if (lock_waiter_count.load(std::memory_order_seq_cst) != 0) { // (a thread was queueing meanwhile: it may have seen the mutex held)
        std::lock_guard lock{k_lock};
        Rearbitrate(addr);
    }
    return true;
}
// Returns true when the word stopped saying "held by owner, with waiters" while watched: the caller tries again.
bool SpinForLock(u64 addr, u32 owner) {
    const long us = LockSpinUs();
    if (us <= 0) return false;
    const u32 held = owner | HandleWaitMask;
    const auto until = Clock::now() + std::chrono::microseconds(us);
    for (;;) {
        for (int i = 0; i < 16; ++i) {
            if (__atomic_load_n(U32At(addr), __ATOMIC_RELAXED) != held) return true;
            __builtin_ia32_pause();
        }
        if (Clock::now() >= until) return false;
    }
}

// ---- address arbitration (WaitForAddress / SignalToAddress) -----------------------------------
struct AddressWaiter {
    u64 addr;
    Waiter* w;
    u32 type = 0; u64 value = 0, lr = 0, thread = 0; Clock::time_point since{};
};
std::list<AddressWaiter> address_waiters;
using AddressWaiterIter = std::list<AddressWaiter>::iterator;
std::unordered_map<u64, std::list<Waiter*>> address_waiter_index; // k_lock held; FIFO within each guest address
std::unordered_map<Waiter*, AddressWaiterIter> address_waiter_nodes; // O(1) removal from the diagnostic/global list
struct ArbiterWaitKey {
    u64 addr, lr, thread; u32 type;
    bool operator<(const ArbiterWaitKey& o) const { return std::tie(thread, addr, lr, type) < std::tie(o.thread, o.addr, o.lr, o.type); }
};
struct ArbiterWaitStat { u64 calls = 0, waited = 0, max_waited = 0; };
std::map<ArbiterWaitKey, ArbiterWaitStat> arbiter_wait_stats; // OOT_ARB_PROFILE; k_lock held
// (OOT_ARB_TRACE) recent arbiter operations, for the addresses a hang is stuck on.
struct ArbiterOp { double t; u64 thread, addr, lr; u32 op, type; s64 value, count; u32 before, after; s32 result; };
std::unordered_map<u64, std::deque<ArbiterOp>> arbiter_history; // last operations per address; k_lock held
double ArbNow() { static const auto t0 = Clock::now(); return std::chrono::duration<double>(Clock::now() - t0).count(); }
bool ArbProfile() { static const bool on = std::getenv("OOT_ARB_PROFILE") != nullptr; return on; } // (once: it was read on every wait)
bool ArbTrace() { static const bool on = std::getenv("OOT_ARB_TRACE") != nullptr; return on; }
void NoteArbiterOp(u32 op, u32 type, u64 addr, s64 value, s64 count, u32 before, s32 result, u64 lr) {
    if (!ArbTrace()) return;
    auto& h = arbiter_history[addr];
    h.push_back({ArbNow(), current_thread ? current_thread->id : 0, addr, lr, op, type, value, count, before, __atomic_load_n(reinterpret_cast<u32*>(addr), __ATOMIC_SEQ_CST), result});
    if (h.size() > 24) h.pop_front();
}
std::unordered_map<u64, std::deque<std::string>> thread_history; // (OOT_ARB_TRACE) recent sync events per thread; k_lock held
void NoteThreadEvent(u64 thread, const char* format, ...) {
    static const bool on = std::getenv("OOT_ARB_TRACE") != nullptr; if (!on) return;
    char text[200]; va_list args; va_start(args, format); std::vsnprintf(text, sizeof text, format, args); va_end(args);
    char line[240]; std::snprintf(line, sizeof line, "%.4f %s", ArbNow(), text);
    auto& h = thread_history[thread]; h.push_back(line); if (h.size() > 16) h.pop_front();
}
struct SyncWaitInfo { u64 thread, lr; std::string kinds; Clock::time_point since; };
std::list<SyncWaitInfo> sync_infos; // (OOT_ARB_TRACE) threads in WaitSynchronization; k_lock held

// OOT_ARB_TRACE: every 3 s, threads blocked in WaitForAddress for over 2 s (hang diagnosis).
void StartArbiterWatchdog() {
    static const bool on = std::getenv("OOT_ARB_TRACE") != nullptr;
    static const bool profile = std::getenv("OOT_ARB_PROFILE") != nullptr;
    static std::once_flag once;
    if (!on && !profile) return;
    std::call_once(once, [] {
        std::thread([] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(3));
                if (AudioUpdateCount) RT_LOG("watchdog: %llu audio renderer updates so far", AudioUpdateCount());
                std::lock_guard lock{k_lock};
                const auto now = Clock::now();
                if (ArbProfile()) {
                    std::vector<std::pair<ArbiterWaitKey, ArbiterWaitStat>> top(arbiter_wait_stats.begin(), arbiter_wait_stats.end());
                    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second.waited > b.second.waited; });
                    RT_LOG("arbiter profile: %zu wait sites", top.size());
                    for (size_t i = 0; i < std::min<size_t>(top.size(), std::getenv("OOT_ARB_PROFILE_TOP") ? (size_t)std::atoi(std::getenv("OOT_ARB_PROFILE_TOP")) : 12); ++i) {
                        const auto& [key, stat] = top[i];
                        RT_LOG("  thread %llu addr %#llx type %u lr %#llx (%s): %llu waits, %.2f ms total, %.2f ms max",
                               (unsigned long long)key.thread, (unsigned long long)key.addr, key.type, (unsigned long long)key.lr,
                               DescribeAddress(key.lr).c_str(),
                               (unsigned long long)stat.calls, stat.waited / 1e6, stat.max_waited / 1e6);
                    }
                    arbiter_wait_stats.clear();
                }
                if (!on) continue;
                for (const auto& l : lock_waiters) {
                    const u32 word = __atomic_load_n(reinterpret_cast<u32*>(l.addr), __ATOMIC_SEQ_CST);
                    auto owner = std::dynamic_pointer_cast<KThread>(GetObject(word & ~HandleWaitMask));
                    auto waiter = std::dynamic_pointer_cast<KThread>(GetObject(l.tag));
                    RT_LOG("mutex: thread %d waits for %#llx = %#x (owner thread %d%s)", waiter ? (int)waiter->id : -1, (unsigned long long)l.addr, word,
                           owner ? (int)owner->id : -1, owner && owner->exited ? ", exited" : "");
                    static std::set<u64> shown_mutexes;
                    if (shown_mutexes.insert(l.addr).second) for (const auto& o : arbiter_history[l.addr])
                        RT_LOG("  %.4f thread %llu %s owner %#llx tag %#llx: %#x -> %#x result %d (lr %#llx)", o.t, (unsigned long long)o.thread,
                               o.op == 2 ? (o.type ? "lock-return" : "lock") : o.op == 3 ? "unlock" : o.op == 4 ? "condvar-wait(releases)" : o.op == 5 ? (o.type ? "condvar-signal(acquired)" : "condvar-signal(queued)") : "?", (unsigned long long)o.value, (unsigned long long)o.count, o.before, o.after, o.result, (unsigned long long)o.lr);
                }
                for (const auto& k : key_waiters) {
                    auto waiter = std::dynamic_pointer_cast<KThread>(GetObject(k.tag));
                    RT_LOG("condvar: thread %d waits on key %#llx (mutex %#llx = %#x)", waiter ? (int)waiter->id : -1, (unsigned long long)k.key, (unsigned long long)k.addr,
                           __atomic_load_n(reinterpret_cast<u32*>(k.addr), __ATOMIC_SEQ_CST));
                }
                for (const auto& i : sync_infos) {
                    if (now - i.since < std::chrono::seconds(2)) continue;
                    RT_LOG("sync wait: thread %llu waits %.1f s on %s(lr %#llx)", (unsigned long long)i.thread, std::chrono::duration<double>(now - i.since).count(), i.kinds.c_str(), (unsigned long long)i.lr);
                    static std::set<u64> shown_threads;
                    if (now - i.since > std::chrono::seconds(10) && shown_threads.insert(i.thread).second)
                        for (const auto& e : thread_history[i.thread]) RT_LOG("  thread %llu: %s", (unsigned long long)i.thread, e.c_str());
                }
                static std::set<u64> dumped;
                for (const auto& a : address_waiters) {
                    if (now - a.since < std::chrono::seconds(10) || dumped.count(a.addr)) continue;
                    dumped.insert(a.addr);
                    RT_LOG("arbiter history for %#llx:", (unsigned long long)a.addr);
                    for (const auto& o : arbiter_history[a.addr]) {
                        RT_LOG("  %.4f thread %llu %s type %u value %lld count %lld: %#x -> %#x result %d (lr %#llx)", o.t, (unsigned long long)o.thread, (o.op == 0 ? "wait" : o.op == 1 ? "signal" : o.op == 2 ? (o.type ? "lock-return" : "lock") : "unlock"), o.type,
                               (long long)o.value, (long long)o.count, o.before, o.after, o.result, (unsigned long long)o.lr); }
                }
                for (const auto& a : address_waiters) {
                    if (now - a.since < std::chrono::seconds(2)) continue;
                    RT_LOG("arbiter: thread %llu waits %.1f s at %#llx type %u for value %#llx (now %#x), lr %#llx",
                           (unsigned long long)a.thread, std::chrono::duration<double>(now - a.since).count(), (unsigned long long)a.addr, a.type,
                           (unsigned long long)a.value, __atomic_load_n(reinterpret_cast<u32*>(a.addr), __ATOMIC_SEQ_CST), (unsigned long long)a.lr);
                }
            }
        }).detach();
    });
}
// Hang report (always on, unless OOT_NO_HANG_WATCH): when a guest mutex wait exceeds 15 s, the
// whole wait graph is printed once - mutex waits with owners, WaitSynchronization waits with
// their handles and cancel state, condition-variable and address waits.
void StartHangWatch() {
    static std::once_flag once;
    static const bool off = std::getenv("OOT_NO_HANG_WATCH") != nullptr;
    if (off) return;
    std::call_once(once, [] {
        std::thread([] {
            rt::SetThreadName("hang-watch");
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                std::lock_guard lock{k_lock};
                const auto now = Clock::now();
                const auto age = [&](Clock::time_point t) { return std::chrono::duration<double>(now - t).count(); };
                const auto id = [](KThread* t) { return t ? (long long)t->id : -1ll; };
                // On request: OOT_HANG_TRIGGER=<path> (the report is made when that file appears).
                // (Mutex waits alone are no sign of a hang: nn::async executors idle with one thread
                // waiting for work while holding the scheduler mutex the others queue on.)
                static const char* trigger = std::getenv("OOT_HANG_TRIGGER");
                if (!trigger || std::remove(trigger) != 0) continue;
                RT_LOG("hang report (requested)");
                // Guest call stacks: the frame-record chain from each blocked thread's x29.
                const auto stack = [](KThread* t) {
                    std::string out; if (!t || !t->cpu) return out;
                    u64 fp = t->cpu->x[29]; char b[32];
                    std::snprintf(b, sizeof b, " %#llx", (unsigned long long)t->cpu->x[30]); out += b;
                    for (int i = 0; i < 14 && fp && fp % 8 == 0 && fp >= 0x1000 && fp < (1ull << 47); ++i) {
                        u64 next = 0, ret = 0;
                        std::memcpy(&next, reinterpret_cast<void*>(fp), 8); std::memcpy(&ret, reinterpret_cast<void*>(fp + 8), 8);
                        if (!ret) break;
                        std::snprintf(b, sizeof b, " %#llx", (unsigned long long)(ret & 0xffffffffffull)); out += b;
                        if (next <= fp) break;
                        fp = next;
                    }
                    return out;
                };
                std::set<KThread*> blocked;
                for (const auto& l : lock_waiters) blocked.insert(l.w->thread);
                for (const Waiter* w : sync_waiters) blocked.insert(w->thread);
                for (const auto& k : key_waiters) blocked.insert(k.w->thread);
                for (const auto& a : address_waiters) blocked.insert(a.w->thread);
                for (KThread* t : blocked) if (t) RT_LOG("  stack of thread %llu:%s", (unsigned long long)t->id, stack(t).c_str());
                for (const auto& l : lock_waiters) {
                    const u32 word = __atomic_load_n(reinterpret_cast<u32*>(l.addr), __ATOMIC_SEQ_CST);
                    auto owner = std::dynamic_pointer_cast<KThread>(GetObject(word & ~HandleWaitMask));
                    RT_LOG("  mutex wait: thread %lld at %#llx = %#x (owner thread %lld%s) for %.1f s, lr %#llx", id(l.w->thread), (unsigned long long)l.addr, word,
                           owner ? (long long)owner->id : -1ll, owner && owner->exited ? ", exited" : "", age(l.w->since), (unsigned long long)l.w->lr);
                }
                for (const Waiter* w : sync_waiters) {
                    std::string hs;
                    for (s32 i = 0; i < w->count && i < 4; ++i) {
                        auto o = GetObject(w->handles[i]); char b[64];
                        std::snprintf(b, sizeof b, " %#x(%s", w->handles[i], o ? o->kind.c_str() : "closed"); hs += b;
                        if (auto t = std::dynamic_pointer_cast<KThread>(o)) { std::snprintf(b, sizeof b, " #%llu", (unsigned long long)t->id); hs += b; }
                        hs += o && o->Signaled() ? ", signaled)" : ")";
                    }
                    KThread* t = w->thread;
                    RT_LOG("  sync wait: thread %lld, %d handles%s, for %.1f s, lr %#llx; cancel flag %d, %llu cancels (last by thread %llu from lr %#llx, %.1f s ago)",
                           id(t), w->count, hs.c_str(), age(w->since), (unsigned long long)w->lr, t ? (int)t->cancel_wait : -1,
                           t ? (unsigned long long)t->cancels : 0ull, t ? (unsigned long long)t->cancelled_by : 0ull, t ? (unsigned long long)t->cancel_lr : 0ull,
                           t && t->cancels ? age(t->cancel_time) : -1.0);
                }
                for (const auto& k : key_waiters)
                    RT_LOG("  condvar wait: thread %lld on key %#llx (mutex %#llx = %#x) for %.1f s, lr %#llx", id(k.w->thread), (unsigned long long)k.key, (unsigned long long)k.addr,
                           __atomic_load_n(reinterpret_cast<u32*>(k.addr), __ATOMIC_SEQ_CST), age(k.w->since), (unsigned long long)k.w->lr);
                std::set<KThread*> involved;
                for (const auto& l : lock_waiters) { involved.insert(l.w->thread);
                    const u32 word = __atomic_load_n(reinterpret_cast<u32*>(l.addr), __ATOMIC_SEQ_CST);
                    if (auto owner = std::dynamic_pointer_cast<KThread>(GetObject(word & ~HandleWaitMask))) involved.insert(owner.get()); }
                for (const Waiter* w : sync_waiters) if (w->count == 0) involved.insert(w->thread);
                for (KThread* t : involved) {
                    if (!t) continue;
                    RT_LOG("  thread %llu recent sync calls (svc 0x1xx = entry, 0x219 = cancel received):", (unsigned long long)t->id);
                    const u32 n = std::min<u32>(t->sync_event_count, 24);
                    for (u32 i = t->sync_event_count - n; i < t->sync_event_count; ++i) { const auto& e = t->sync_events[i % 24];
                        RT_LOG("    %.4f s ago: svc %#x arg %#llx result %#x lr %#llx", age(e.t), e.svc, (unsigned long long)e.arg, e.result, (unsigned long long)e.lr); }
                }
                for (const auto& a : address_waiters)
                    RT_LOG("  address wait: thread %lld at %#llx type %u value %#llx (now %#x) for %.1f s, lr %#llx", id(a.w->thread), (unsigned long long)a.addr, a.type,
                           (unsigned long long)a.value, __atomic_load_n(reinterpret_cast<u32*>(a.addr), __ATOMIC_SEQ_CST), age(a.w->since), (unsigned long long)a.w->lr);
            }
        }).detach();
    });
}
s32 WakeAddress(u64 addr, s32 count) {
    s32 woken = 0;
    auto indexed = address_waiter_index.find(addr);
    if (indexed == address_waiter_index.end()) return 0;
    auto& waiters = indexed->second;
    while (!waiters.empty() && (count <= 0 || woken < count)) {
        Waiter* waiter = waiters.front();
        waiters.pop_front();
        if (auto node = address_waiter_nodes.find(waiter); node != address_waiter_nodes.end()) {
            address_waiters.erase(node->second);
            address_waiter_nodes.erase(node);
            waiter->Wake(); // (last: the thread may leave its wait, and the Waiter with it, at once)
            ++woken;
        }
    }
    if (waiters.empty()) address_waiter_index.erase(indexed);
    return woken;
}

s32 CountAddressWaiters(u64 addr) {
    const auto it = address_waiter_index.find(addr);
    return it == address_waiter_index.end() ? 0 : (s32)it->second.size();
}

void RemoveAddressWaiter(Waiter* waiter) {
    auto node = address_waiter_nodes.find(waiter);
    if (node == address_waiter_nodes.end()) return;
    const u64 addr = node->second->addr;
    address_waiters.erase(node->second);
    address_waiter_nodes.erase(node);
    auto indexed = address_waiter_index.find(addr);
    if (indexed != address_waiter_index.end()) {
        auto& queue = indexed->second;
        queue.remove(waiter);
        if (queue.empty()) address_waiter_index.erase(indexed);
    }
}

// ---- memory ------------------------------------------------------------------------------------
// Guest memory is private anonymous memory everywhere (OOT_ANONYMOUS_MEMORY): AMD's Vulkan drivers import only
// anonymous pages (VK_EXT_external_memory_host, the kernel's userptr), so a shared memfd heap could not reach the
// GPU on the Steam Deck. Stacks mapped from the heap (SvcMapMemory) are copies then: the source pages are
// inaccessible while mapped, so a copy is exact (copied back on unmap). Discarded pages read as zero again.
#define OOT_ANONYMOUS_MEMORY 1
#ifdef _WIN32
constexpr int DiscardAdvice = MADV_REMOVE;  // (platform.cpp: decommit)
#else
constexpr int DiscardAdvice = MADV_DONTNEED; // (private anonymous: zero-filled on the next access)
#endif
u64 heap_size = 0;
bool heap_reserved = false;
int heap_fd = -1;
constexpr u64 AliasBase = 0x1800000000ULL, AliasSize = 0x1000000000ULL;
int physical_fd = -1;
std::map<u64, u64> physical_mappings; // base -> size, nonoverlapping merged intervals

struct StackMapping {
    u64 destination, source, size;
};
std::map<u64, StackMapping> stack_mappings; // destination -> mapping; protected by k_lock
bool memory_regions_dirty = true; // k_lock held; cached SvcQueryMemory map

bool ContainsRange(u64 base, u64 length, u64 address, u64 size) {
    return size && address >= base && size <= length && address - base <= length - size;
}

bool Overlaps(u64 a, u64 size_a, u64 b, u64 size_b) {
    return a < b + size_b && b < a + size_a;
}

u32 SvcMapMemory(Cpu* c, bool map) {
    const u64 dst = c->x[0], src = c->x[1], size = c->x[2];
    if (dst & 0xfff) return ResultInvalidAddress;
    if ((src & 0xfff) || !size || (size & 0xfff)) return ResultInvalidSize;
    if (!ContainsRange(StackBase, StackSize, dst, size)) return ResultInvalidMemoryRegion;
    std::lock_guard lock{k_lock};
    int source_fd = heap_fd;
    u64 source_offset = src - HeapBase;
    if (!ContainsRange(HeapBase, heap_size, src, size)) {
        auto it = physical_mappings.upper_bound(src);
        if (it == physical_mappings.begin()) return ResultInvalidCurrentMemory;
        --it;
        if (!ContainsRange(it->first, it->second, src, size)) return ResultInvalidCurrentMemory;
        source_fd = physical_fd;
        source_offset = src - AliasBase;
    }
    if (map) {
        for (const auto& [address, m] : stack_mappings)
            if (Overlaps(dst, size, m.destination, m.size) || Overlaps(src, size, m.source, m.size))
                return ResultInvalidCurrentMemory;
        // Both mappings use the same pages. Protect the original heap address until unmap,
        // matching the SDK's ownership transfer of heap storage to an alias stack.
#if OOT_ANONYMOUS_MEMORY
        // No shared mappings: the source pages are inaccessible while mapped, so a copy is an
        // exact stand-in (copied back on unmap).
        (void)source_fd; (void)source_offset;
        if (mprotect(reinterpret_cast<void*>(dst), size, PROT_READ | PROT_WRITE) != 0) return ResultOutOfResource;
        std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<void*>(src), size);
#else
        void* p = mmap(reinterpret_cast<void*>(dst), size, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_FIXED, source_fd, source_offset);
        if (p == MAP_FAILED) return ResultOutOfResource;
#endif
        if (mprotect(reinterpret_cast<void*>(src), size, PROT_NONE) != 0)
            Fatal("cannot protect stack source pages");
        stack_mappings.emplace(dst, StackMapping{dst, src, size});
        memory_regions_dirty = true;
    } else {
        const auto it = stack_mappings.find(dst);
        if (it == stack_mappings.end() || it->second.source != src || it->second.size != size)
            return ResultInvalidCurrentMemory;
        // Replace only the mapping we own, retaining the reserved address range.
#if OOT_ANONYMOUS_MEMORY
        if (mprotect(reinterpret_cast<void*>(src), size, PROT_READ | PROT_WRITE) != 0)
            Fatal("cannot restore stack source pages");
        std::memcpy(reinterpret_cast<void*>(src), reinterpret_cast<void*>(dst), size);
        if (madvise(reinterpret_cast<void*>(dst), size, DiscardAdvice) != 0) return ResultOutOfResource;
#else
        void* p = mmap(reinterpret_cast<void*>(dst), size, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) return ResultOutOfResource;
        if (mprotect(reinterpret_cast<void*>(src), size, PROT_READ | PROT_WRITE) != 0)
            Fatal("cannot restore stack source pages");
#endif
        stack_mappings.erase(it);
        memory_regions_dirty = true;
    }
    return ResultSuccess;
}

// Memory the process uses besides the heap: its modules (program size as the SDK computes it).
u64 ProgramSize() {
    u64 size = 0;
    for (const auto& m : Modules()) size += (m.size + 0xfff) & ~0xfffULL;
    return size;
}
constexpr u64 SystemResourceBudget = 0x4000000; // enable SDK VAMM metadata allocation (64 MiB)

u64 PhysicalMemorySize() {
    u64 size = 0;
    for (const auto& [base, length] : physical_mappings) size += length;
    return size;
}

// MapPhysicalMemory / UnmapPhysicalMemory: back (or release) pages of the reserved alias region.
u32 SvcMapPhysicalMemory(Cpu* c, bool map) {
    const u64 addr = c->x[0], size = c->x[1];
    if (addr & 0xfff) return ResultInvalidAddress;
    if (!size || (size & 0xfff)) return ResultInvalidSize;
    if (!ContainsRange(AliasBase, AliasSize, addr, size)) return ResultInvalidMemoryRegion;
    std::lock_guard lock{k_lock};
    for (const auto& [address, m] : stack_mappings)
        if (Overlaps(addr, size, m.source, m.size)) return ResultInvalidCurrentMemory;
    if (mprotect(reinterpret_cast<void*>(addr), size, map ? PROT_READ | PROT_WRITE : PROT_NONE) != 0)
        return ResultOutOfResource;
    if (!map && madvise(reinterpret_cast<void*>(addr), size, DiscardAdvice) != 0)
        Fatal("cannot discard unmapped physical pages");
    { static u64 mapped = 0; mapped = map ? mapped + size : mapped - std::min(mapped, size);
      static u64 shown = 0; if (shown++ < 20) RT_LOG("memory: physical %s %#llx+%#llx (%llu MiB mapped)", map ? "map" : "unmap", (unsigned long long)addr, (unsigned long long)size, (unsigned long long)(mapped >> 20)); }
    u64 begin = addr, end = addr + size;
    for (auto it = physical_mappings.begin(); it != physical_mappings.end();) {
        const u64 old_begin = it->first, old_end = old_begin + it->second;
        if (old_end < begin || old_begin > end) { ++it; continue; }
        it = physical_mappings.erase(it);
        if (map) {
            begin = std::min(begin, old_begin);
            end = std::max(end, old_end);
        } else {
            if (old_begin < begin) physical_mappings.emplace(old_begin, begin - old_begin);
            if (old_end > end) { physical_mappings.emplace(end, old_end - end); break; }
        }
    }
    if (map) physical_mappings.emplace(begin, end - begin);
    memory_regions_dirty = true;
    return 0;
}

struct Region {
    u64 base, size;
    u32 state, perm;
    u32 attr = 0;
};
std::vector<Region> memory_regions;

} // namespace
KThread* ThisGuestThread() { return current_thread; }

// ---- threads -----------------------------------------------------------------------------------
struct ThreadExit {};

KThread* CurrentKThread() { return current_thread; }

// Per-core execution. On the console, threads sharing a core never run at the same time, and
// games rely on it (per-core job queues and scratch indexed by GetCurrentProcessorNumber, threads
// that pin themselves to a core to work on its data). A guest thread holds its core's lock while
// it runs guest code and gives it up for every SVC (each one a possible reschedule point).
// Enabled with OOT_CORE_LOCKS=1 (experimental).
namespace {
std::mutex core_locks[8];
thread_local int held_core = -1;
thread_local int svc_core = -1; // the core held when the current SVC was entered
bool CoreLocksEnabled() {
    // Off by default: without priority scheduling a busy thread can starve the others on its
    // core (the audio DSP threads run nearly continuously), which deadlocks guest mutex hand-offs.
    static const bool enabled = [] { const char* v = std::getenv("OOT_CORE_LOCKS"); return v && std::strcmp(v, "0") != 0; }();
    return enabled;
}
} // namespace
void EnterCore() {
    if (!CoreLocksEnabled() || !current_thread || held_core >= 0) return;
    const int ideal = std::clamp(current_thread->core, 0, 7);
    // A thread allowed on several cores takes any free one, its ideal core first.
    const u64 mask = current_thread->affinity & 0xff;
    if (mask & ~(1ULL << ideal)) {
        for (int i = 0; i < 8; ++i) {
            const int core = (ideal + i) % 8;
            if ((mask >> core & 1) && core_locks[core].try_lock()) { held_core = core; return; }
        }
    }
    core_locks[ideal].lock();
    held_core = ideal;
}
// The core the current thread runs on (its ideal core when not holding one).
s32 CurrentCore() {
    if (held_core >= 0) return held_core;
    if (svc_core >= 0) return svc_core;
    return current_thread ? std::max(current_thread->core, 0) : 0;
}
bool HoldsCore() { return held_core >= 0; }
void LeaveCore() {
    if (held_core < 0) return;
    core_locks[held_core].unlock();
    held_core = -1;
}

void BindThread(KThread* t) {
    current_thread = t;
    BindCpu(t->cpu);
    EnterCore();
}

// The console runs the ready thread with the best priority and nothing else on its core; a PC's scheduler gives every
// thread its share. So while an area loads, the game's loader, decompression and bank threads (which the game itself
// put below its main thread, priority 44 as shipped) take time from the main and render threads, and frames come
// late. A guest thread below the main thread's priority runs with a host nice value: the scheduler then lets the
// frame's own threads go first and the background work takes what is left, as on the console. Never the other way:
// raising a thread above the others needs privileges, and nothing here depends on it. OOT_THREAD_NICE=0: off;
// =n: n nice steps per priority step, in tenths (default 10, at most nice 15).
void ApplyThreadPriority(KThread* t) {
#ifdef __linux__
    static const int scale = std::getenv("OOT_THREAD_NICE") ? std::atoi(std::getenv("OOT_THREAD_NICE")) : 10;
    if (scale <= 0 || !t || !t->host_tid) return;
    const int nice = std::clamp((t->priority - 44) * scale / 10, 0, 15);
    errno = 0;
    const int now = getpriority(PRIO_PROCESS, (id_t)t->host_tid);
    if (errno || now == nice) return;
    // (going back up is refused without privileges on most systems: then the thread keeps what it has)
    if (setpriority(PRIO_PROCESS, (id_t)t->host_tid, nice) == 0) {
        static std::atomic<int> said{0};
        if (said++ < 12) RT_LOG("thread %llu (entry %#llx): priority %d, host nice %d", (unsigned long long)t->id, (unsigned long long)t->entry, t->priority, nice);
    }
#elif defined(_WIN32)
    // (Windows: the same, as thread priorities, while it is tried: OOT_THREAD_NICE=10 turns it on there. On a laptop's
    // few cores the game's loader and streaming threads take time from its main thread as equals. Windows lets a
    // thread's priority go back up too. Its main thread, one step below the base, stays normal.)
    static const int scale = std::getenv("OOT_THREAD_NICE") ? std::atoi(std::getenv("OOT_THREAD_NICE")) : 0;
    if (scale <= 0 || !t || !t->host_tid) return;
    const int nice = std::clamp((t->priority - 44) * scale / 10, 0, 15);
    if (t->host_nice == nice) return;
    if (rt::SetThreadNice(t->host_tid, nice)) {
        t->host_nice = nice;
        static std::atomic<int> said{0};
        if (said++ < 12) RT_LOG("thread %llu (entry %#llx): priority %d, host nice %d", (unsigned long long)t->id, (unsigned long long)t->entry, t->priority, nice);
    }
#else
    (void)t;
#endif
}

namespace {

void RunThread(std::shared_ptr<KThread> t) {
    BindThread(t.get());
#ifdef __linux__
    { std::lock_guard lock{k_lock}; t->host_tid = (int)syscall(SYS_gettid); ApplyThreadPriority(t.get()); }
#elif defined(_WIN32)
    { std::lock_guard lock{k_lock}; t->host_tid = rt::HostThreadId(); ApplyThreadPriority(t.get()); }
#endif
    { // host name: guest thread id and entry (profiles and debuggers show it)
        char name[16]; std::snprintf(name, sizeof name, "g%u-%llx", t->id, (unsigned long long)(t->entry & 0xffffff));
        rt::SetThreadName(name);
    }
    try {
        CallGuest(t->cpu, t->entry, {t->arg, t->handle});
    } catch (const ThreadExit&) {
    }
    LeaveCore();
    std::lock_guard lock{k_lock};
    t->exited = true;
    NotifySync();
}

u32 SvcCreateThread(Cpu* c) {
    auto t = std::make_shared<KThread>();
    t->kind = "thread";
    t->entry = c->x[1];
    t->arg = c->x[2];
    t->stack_top = c->x[3];
    t->priority = (s32)c->x[4];
    t->core = (s32)c->x[5] == -2 ? 0 : (s32)c->x[5];
    t->id = next_thread_id++;
    t->tlr = ArenaAlloc(0x200, 0x200);
    t->cpu = CreateCpu(t->stack_top, t->tlr);
    std::lock_guard lock{k_lock};
    t->handle = AddHandle(t);
    *reinterpret_cast<u32*>(t->tlr + 0x110) = t->handle; // current thread handle, read by the SDK
    static const bool trace = std::getenv("OOT_THREAD_TRACE") != nullptr;
    if (trace) {
        // (with the guest's callers: the frame-record chain from x29)
        std::string chain;
        char word[24];
        std::snprintf(word, sizeof word, " %llx", (unsigned long long)c->x[30]); chain += word;
        u64 fp = c->x[29];
        for (int d = 0; d < 10 && fp && fp % 8 == 0 && fp >= 0x1000 && fp < (1ull << 47); ++d) {
            u64 next = 0, ret = 0;
            std::memcpy(&next, reinterpret_cast<void*>(fp), 8); std::memcpy(&ret, reinterpret_cast<void*>(fp + 8), 8);
            std::snprintf(word, sizeof word, " %llx", (unsigned long long)ret); chain += word;
            if (next <= fp) break;
            fp = next;
        }
        RT_LOG("thread %u created: entry %#llx arg %#llx priority %d core %d by%s", t->id, (unsigned long long)t->entry, (unsigned long long)t->arg, t->priority, (s32)c->x[5], chain.c_str());
    }
    c->x[1] = t->handle;
    return ResultSuccess;
}

u32 SvcStartThread(Cpu* c) {
    std::shared_ptr<KThread> t;
    {
        std::lock_guard lock{k_lock};
        t = std::dynamic_pointer_cast<KThread>(GetObject((u32)c->x[0]));
    }
    if (!t) return ResultInvalidHandle;
    t->host = std::thread(RunThread, t);
    t->host.detach();
    return ResultSuccess;
}

u32 SvcWaitSynchronization(Cpu* c) {
    const u32* list = reinterpret_cast<const u32*>(c->x[1]);
    const s32 count = (s32)c->x[2];
    const s64 timeout = (s64)c->x[3];
    std::vector<std::shared_ptr<KObject>> objects;
    std::unique_lock lock{k_lock};
    for (s32 i = 0; i < count; ++i) {
        auto obj = GetObject(list[i]);
        if (!obj) return ResultInvalidHandle;
        objects.push_back(obj);
    }
    const auto deadline = Deadline(timeout);
    Waiter w; w.lr = c->x[30]; w.thread = current_thread; w.count = count;
    for (s32 i = 0; i < count && i < 4; ++i) w.handles[i] = list[i];
    struct SyncTrace { SyncTrace(std::list<SyncWaitInfo>::iterator i, bool on) : it(i), active(on) {} ~SyncTrace() { if (active) sync_infos.erase(it); } std::list<SyncWaitInfo>::iterator it; bool active; };
    static const bool trace_waits = std::getenv("OOT_ARB_TRACE") != nullptr;
    std::list<SyncWaitInfo>::iterator info_it{};
    if (trace_waits && timeout != 0) {
        std::string kinds; for (auto& o : objects) { kinds += o->kind; if (auto t = std::dynamic_pointer_cast<KThread>(o)) kinds += "#" + std::to_string(t->id); kinds += ' '; }
        info_it = sync_infos.insert(sync_infos.end(), {current_thread ? current_thread->id : 0, c->x[30], kinds, Clock::now()});
        StartArbiterWatchdog();
    }
    SyncTrace sync_trace{info_it, trace_waits && timeout != 0};
    const u64 me = current_thread ? current_thread->id : 0;
    NoteThreadEvent(me, "wait %d handles timeout %lld (lr %#llx) cancel flag %d", count, (long long)timeout, (unsigned long long)c->x[30], current_thread ? (int)current_thread->cancel_wait : -1);
    struct ExitNote { u64 me; Cpu* c; ~ExitNote() { NoteThreadEvent(me, "wait returned (x1 %#llx)", (unsigned long long)c->x[1]); } } exit_note{me, c};
    for (;;) {
        for (s32 i = 0; i < count; ++i) {
            if (objects[i]->Signaled()) {
                c->x[1] = (u64)i;
                return ResultSuccess;
            }
        }
        if (timeout == 0) return ResultTimedOut;
        if (current_thread && current_thread->cancel_wait) {
            current_thread->cancel_wait = false;
            return ResultCancelled;
        }
        w.woken = false;
        sync_waiters.push_back(&w);
        const bool ok = Block(lock, w, deadline);
        sync_waiters.remove(&w);
        if (!ok) return ResultTimedOut;
    }
}

u32 SvcArbitrateLockImpl(Cpu* c) {
    const u32 owner = (u32)c->x[0];
    const u64 addr = c->x[1];
    const u32 tag = (u32)c->x[2];
    if (SpinForLock(addr, owner)) return ResultSuccess;
    std::unique_lock lock{k_lock};
    lock_waiter_count.fetch_add(1, std::memory_order_seq_cst); // (before the word is read: see lock_waiter_count)
    if (__atomic_load_n(U32At(addr), __ATOMIC_SEQ_CST) != (owner | HandleWaitMask)) { lock_waiter_count.fetch_sub(1, std::memory_order_seq_cst); return ResultSuccess; }
    Waiter w; w.lr = c->x[30]; w.thread = current_thread;
    lock_waiters.push_back({addr, tag, &w});
    StartHangWatch();
    Block(lock, w, Clock::time_point::max(), false);
    return ResultSuccess;
}

u32 SvcArbitrateUnlockImpl(Cpu* c) {
    if (FastUnlock(c->x[0])) return ResultSuccess;
    std::lock_guard lock{k_lock};
    ReleaseMutex(c->x[0]);
    return ResultSuccess;
}

u32 SvcWaitProcessWideKeyAtomic(Cpu* c) {
    const u64 addr = c->x[0], key = c->x[1];
    const u32 tag = (u32)c->x[2];
    const s64 timeout = (s64)c->x[3];
    std::unique_lock lock{k_lock};
    NoteArbiterOp(4, 0, addr, (s64)key, (s64)tag, __atomic_load_n(U32At(addr), __ATOMIC_SEQ_CST), -1, c->x[30]);
    // The "has waiters" key is set BEFORE the mutex is released, as the console kernel does: the
    // SDK's Signal reads the key in user mode and skips the SVC when it is 0, so a signaller that
    // took the released mutex before the key was set lost the wakeup for good (boot hangs in the
    // movie player's NuCachedSource2/ALooper hand-off).
    Waiter w; w.lr = c->x[30]; w.thread = current_thread;
    key_waiters.push_back({key, addr, tag, &w});
    __atomic_store_n(U32At(key), 1u, __ATOMIC_SEQ_CST);
    ReleaseMutex(addr);
    const bool ok = Block(lock, w, Deadline(timeout), false);
    if (!ok) {
        // Timed out while still waiting on the key (a signal would have woken or queued us).
        auto it = std::find_if(key_waiters.begin(), key_waiters.end(), [&](auto& kw) { return kw.w == &w; });
        if (it != key_waiters.end()) {
            key_waiters.erase(it);
            return ResultTimedOut;
        }
        // Signalled and queued on the mutex: wait for the hand-off.
        auto lw = std::find_if(lock_waiters.begin(), lock_waiters.end(), [&](auto& l) { return l.w == &w; });
        if (lw != lock_waiters.end()) Block(lock, w, Clock::time_point::max(), false);
    }
    return ResultSuccess;
}

u32 SvcSignalProcessWideKey(Cpu* c) {
    const u64 key = c->x[0];
    const s32 count = (s32)c->x[1];
    std::lock_guard lock{k_lock};
    s32 n = 0;
    for (auto it = key_waiters.begin(); it != key_waiters.end() && (count <= 0 || n < count);) {
        if (it->key != key) { ++it; continue; }
        const KeyWaiter kw = *it;
        it = key_waiters.erase(it);
        ++n;
        const u32 before = __atomic_load_n(U32At(kw.addr), __ATOMIC_SEQ_CST);
        if (AcquireOrQueue(kw.addr, kw.tag, kw.w)) {
            kw.w->Wake();
            NoteArbiterOp(5, 1, kw.addr, (s64)key, (s64)kw.tag, before, 0, c->x[30]);
        } else {
            kw.w->woken = false; // now waits for the mutex hand-off
            NoteArbiterOp(5, 0, kw.addr, (s64)key, (s64)kw.tag, before, 0, c->x[30]);
        }
    }
    if (std::none_of(key_waiters.begin(), key_waiters.end(), [&](auto& kw) { return kw.key == key; }))
        __atomic_store_n(U32At(key), 0u, __ATOMIC_SEQ_CST);
    return ResultSuccess;
}

u32 SvcWaitForAddressImpl(Cpu* c) {
    const u64 addr = c->x[0];
    const u32 type = (u32)c->x[1];
    const s64 timeout = (s64)c->x[3];
    // OOT_WAIT_SPIN_US=<n>: a thread about to wait for a word to change watches it for that long first. The game's job
    // system hands work between its threads through such waits many times a frame, and a sleeping thread takes tens
    // of microseconds to come back; the word changing while it is watched is the same as the call arriving later.
    {static std::atomic<long>& spin_knob = Knob("wait_spin_us", std::getenv("OOT_WAIT_SPIN_US") ? std::atol(std::getenv("OOT_WAIT_SPIN_US")) : 0L);
     const long spin_us = spin_knob.load(std::memory_order_relaxed);
     if (spin_us > 0 && type == 2 && timeout != 0) {
        const auto until = Clock::now() + std::chrono::microseconds(spin_us);
        const u32 expected = (u32)c->x[2];
        for (;;) {
            if (__atomic_load_n(U32At(addr), __ATOMIC_RELAXED) != expected) return ResultInvalidState;
            if (Clock::now() >= until) break;
#if defined(__x86_64__) || defined(__i386__)
            for (int i = 0; i < 8; ++i) __builtin_ia32_pause();
#endif
        }
     }}
    // (a wait whose word already differs returns at once without the kernel's lock: the same answer the check under
    // the lock gives a moment later, and the job threads' hand-offs ask this hundreds of times a frame, all through
    // that one lock. The decrementing kind changes the word and stays under it.)
    if (type == 0 && !((s32)__atomic_load_n(U32At(addr), __ATOMIC_SEQ_CST) < (s32)c->x[2])) return ResultInvalidState;
    if (type == 2 && __atomic_load_n(U32At(addr), __ATOMIC_SEQ_CST) != (u32)c->x[2]) return ResultInvalidState;
    if (type == 3 && __atomic_load_n(reinterpret_cast<u64*>(addr), __ATOMIC_SEQ_CST) != c->x[2]) return ResultInvalidState;
    std::unique_lock lock{k_lock};
    switch (type) {
    case 0: // WaitIfLessThan
        if (!((s32)__atomic_load_n(U32At(addr), __ATOMIC_SEQ_CST) < (s32)c->x[2])) return ResultInvalidState;
        break;
    case 1: { // DecrementAndWaitIfLessThan
        // Atomic: guest threads change the word with exclusive accesses without the kernel lock,
        // and a separate load and store lost their updates (job-system hangs).
        u32 v = __atomic_load_n(U32At(addr), __ATOMIC_SEQ_CST);
        do {
            if (!((s32)v < (s32)c->x[2])) return ResultInvalidState;
        } while (!__atomic_compare_exchange_n(U32At(addr), &v, v - 1, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
        break;
    }
    case 2: // WaitIfEqual
        if (__atomic_load_n(U32At(addr), __ATOMIC_SEQ_CST) != (u32)c->x[2]) return ResultInvalidState;
        break;
    case 3: // WaitIfEqual64
        if (__atomic_load_n(reinterpret_cast<u64*>(addr), __ATOMIC_SEQ_CST) != c->x[2]) return ResultInvalidState;
        break;
    default:
        Fatal("WaitForAddress: arbitration type %u", type);
    }
    if (timeout == 0) return ResultTimedOut;
    Waiter w; w.lr = c->x[30]; w.thread = current_thread;
    address_waiters.push_back({addr, &w, type, c->x[2], c->x[30], current_thread ? current_thread->id : 0, Clock::now()});
    address_waiter_index[addr].push_back(&w);
    address_waiter_nodes[&w] = std::prev(address_waiters.end());
    StartArbiterWatchdog();
    const auto wait_start = Clock::now();
    if (!Block(lock, w, Deadline(timeout), false)) {
        if (ArbProfile()) {
            const u64 waited = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - wait_start).count();
            auto& stat = arbiter_wait_stats[{addr, c->x[30], current_thread ? current_thread->id : 0, type}]; ++stat.calls; stat.waited += waited; stat.max_waited = std::max(stat.max_waited, waited);
        }
        RemoveAddressWaiter(&w);
        return ResultTimedOut;
    }
    if (ArbProfile()) {
        if (!lock.owns_lock()) lock.lock();
        const u64 waited = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - wait_start).count();
        auto& stat = arbiter_wait_stats[{addr, c->x[30], current_thread ? current_thread->id : 0, type}]; ++stat.calls; stat.waited += waited; stat.max_waited = std::max(stat.max_waited, waited);
    }
    return ResultSuccess;
}

u32 SvcSignalToAddressImpl(Cpu* c) {
    const u64 addr = c->x[0];
    const u32 type = (u32)c->x[1];
    const s32 value = (s32)c->x[2];
    const s32 count = (s32)c->x[3];
    std::lock_guard lock{k_lock};
    switch (type) {
    case 0: // Signal
        break;
    case 1: { // SignalAndIncrementIfEqual
        u32 expected = (u32)value;
        if (!__atomic_compare_exchange_n(U32At(addr), &expected, (u32)(value + 1), false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
            return ResultInvalidState;
        break;
    }
    case 2: { // SignalAndModifyByWaitingCountIfEqual
        const s32 waiters = CountAddressWaiters(addr);
        s32 new_value;
        if (count <= 0) new_value = waiters > 0 ? value - 2 : value + 1;
        else if (waiters > 0) new_value = (waiters - 1) < count ? value - 1 : value;
        else new_value = value + 1;
        u32 expected = (u32)value;
        if (new_value != value) {
            if (!__atomic_compare_exchange_n(U32At(addr), &expected, (u32)new_value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                return ResultInvalidState;
        } else if (__atomic_load_n(U32At(addr), __ATOMIC_SEQ_CST) != (u32)value) {
            return ResultInvalidState;
        }
        break;
    }
    default:
        Fatal("SignalToAddress: signal type %u", type);
    }
    WakeAddress(addr, count);
    return ResultSuccess;
}

// (The history these keep is OOT_ARB_TRACE's. Its notes took the kernel's lock whether it was on or not: two more
// acquisitions around every wait, signal, lock and unlock, the calls the game's job threads make most, on the one
// lock they all share.)
u32 SvcArbitrateLock(Cpu* c) {
    const u64 addr = c->x[1], lr = c->x[30];
    const u32 before = __atomic_load_n(reinterpret_cast<u32*>(addr), __ATOMIC_SEQ_CST);
    if (ArbTrace()) { std::lock_guard lock{k_lock}; NoteArbiterOp(2, 0, addr, (s64)c->x[0], (s64)c->x[2], before, -1, lr); }
    const u32 r = SvcArbitrateLockImpl(c);
    if (ArbTrace()) { std::lock_guard lock{k_lock}; NoteArbiterOp(2, 1, addr, (s64)c->x[0], (s64)c->x[2], before, (s32)r, lr); }
    return r;
}
u32 SvcArbitrateUnlock(Cpu* c) {
    const u64 addr = c->x[0], lr = c->x[30];
    const u32 before = __atomic_load_n(reinterpret_cast<u32*>(addr), __ATOMIC_SEQ_CST);
    const u32 r = SvcArbitrateUnlockImpl(c);
    if (ArbTrace()) { std::lock_guard lock{k_lock}; NoteArbiterOp(3, 0, addr, 0, 0, before, (s32)r, lr); }
    return r;
}
u32 SvcWaitForAddress(Cpu* c) {
    const u64 addr = c->x[0], lr = c->x[30]; const u32 type = (u32)c->x[1]; const s64 value = (s64)c->x[2];
    const u32 before = __atomic_load_n(reinterpret_cast<u32*>(addr), __ATOMIC_SEQ_CST);
    if (ArbTrace()) { std::lock_guard lock{k_lock}; NoteArbiterOp(0, type, addr, value, -1, before, -1, lr); }
    const u32 r = SvcWaitForAddressImpl(c);
    if (ArbTrace()) { std::lock_guard lock{k_lock}; NoteArbiterOp(0, type, addr, value, -2, before, (s32)r, lr); }
    return r;
}
u32 SvcSignalToAddress(Cpu* c) {
    const u64 addr = c->x[0], lr = c->x[30]; const u32 type = (u32)c->x[1];
    const u32 before = __atomic_load_n(reinterpret_cast<u32*>(addr), __ATOMIC_SEQ_CST);
    const u32 r = SvcSignalToAddressImpl(c);
    if (ArbTrace()) { std::lock_guard lock{k_lock}; NoteArbiterOp(1, type, addr, (s64)(s32)c->x[2], (s64)(s32)c->x[3], before, (s32)r, lr); }
    return r;
}

u32 SvcCreateEvent(Cpu* c) {
    auto e = std::make_shared<KEvent>();
    e->kind = "event";
    std::lock_guard lock{k_lock};
    c->x[1] = AddHandle(e);
    c->x[2] = AddHandle(e);
    return ResultSuccess;
}

u32 SetEvent(u32 handle, bool value) {
    std::lock_guard lock{k_lock};
    auto e = std::dynamic_pointer_cast<KEvent>(GetObject(handle));
    if (!e) return ResultInvalidHandle;
    e->signaled = value;
    if (value) NotifySync();
    return ResultSuccess;
}

u32 SvcGetInfo(Cpu* c) {
    const u32 type = (u32)c->x[1];
    const u64 sub = c->x[3];
    u64 v = 0;
    // (the kernel's lock only for the answers that read what it guards: the others are constants or a clock, and the
    // SDK asks for one of them from the job threads all the time)
    std::unique_lock lock{k_lock, std::defer_lock};
    if (type == 7 || type == 20 || type == 22) lock.lock();
    switch (type) {
    case 0: { // core mask (OOT_CORE_MASK=<hex>, a test: the cores the game is told it has)
        static const u64 cores = [] { const char* e = std::getenv("OOT_CORE_MASK"); const u64 m = e ? std::strtoull(e, nullptr, 16) : 0; return m ? m : 0xffull; }();
        v = cores; break;
    }
    case 1: v = 0xfffffffffffffff0ULL; break;            // priority mask
    case 2: v = AliasBase; break;                        // alias region
    case 3: v = AliasSize; break;
    case 4: v = HeapBase; break;                         // heap region
    case 5: v = HeapReserve; break;
    case 6: v = 0x300000000ULL; break;                   // total memory (12 GiB)
    case 7: v = heap_size + ProgramSize() + PhysicalMemorySize(); break;
    case 8: v = 0; break;                                // debugger attached
    case 11: v = 0x0123456789abcdefULL ^ sub; break;     // random entropy
    case 12: v = 0x8000000ULL; break;                    // ASLR region
    case 13: v = 0x7ff8000000ULL; break;
    case 14: v = StackBase; break;                       // stack region
    case 15: v = StackSize; break;
    case 16: v = SystemResourceBudget; break;            // nonzero enables the SDK VAMM manager
    case 17: v = 0; break;                              // host manages metadata outside guest memory
    case 18: v = 0x0400486024DEC000ULL; break;           // program id
    case 20: { // The SDK stores dying-message metadata in the process exception context.
        static const u64 exception_context = ArenaAlloc(0x1000, 0x1000);
        v = exception_context; break;
    }
    case 21: v = 0x300000000ULL; break;
    case 22: v = heap_size + ProgramSize() + PhysicalMemorySize(); break;
    case 23: v = 1; break;                               // is application
    case 24: v = 0x100; break;                           // free thread count
    case 25: v = rt_cntpct(); break;                     // thread tick count
    case 10: v = 0; break;                               // idle tick count
    case 26: v = 1; break;                               // is SVC permitted
    case 27: case 28: case 34: case 37: case 38: v = 0; break;
    case 29: v = AliasBase + AliasSize / 2; break;       // (Switch 2) VAMM region: upper half of alias
    case 30: v = AliasSize / 2; break;
    case 31: case 32: v = 0; break;                      // (Switch 2) remote memory usage
    case 33: v = 0x1000; break;                          // (Switch 2) page granule
    default:
        RT_LOG("GetInfo: unknown type %u sub %#llx", type, (unsigned long long)sub);
        return 0xF001;
    }
    c->x[1] = v;
    return ResultSuccess;
}

// A fixed place of the game's could not be reserved: something of the system's or a driver's sits there already.
// Windows lays a process out differently at every start, so starting again usually finds the place free - twice at
// most, then the error is shown.
[[noreturn]] void ReserveFailed(const char* what) {
#ifdef _WIN32
    const char* tried = std::getenv("OOT_RESERVE_RETRIES"); const int n = tried ? std::atoi(tried) : 0;
    if (n < 2) {
        RT_LOG("%s: its place in memory is taken; starting again (attempt %d)", what, n + 2);
        _putenv_s("OOT_RESERVE_RETRIES", n ? "2" : "1");
        rt::RestartProcess();
    }
#endif
    Fatal("%s", what);
}
// The heap's 16 GiB of addresses, reserved at start-up with the other regions (InitializeKernel): reserved only when
// the game first asked for its heap, after the graphics driver had loaded and thousands of pipelines were being
// made, the driver's own memory could already lie there.
void ReserveHeap() {
    if (heap_reserved) return;
    {
#if OOT_ANONYMOUS_MEMORY
        void* p = mmap(reinterpret_cast<void*>(HeapBase), HeapReserve, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | MAP_NORESERVE, -1, 0);
#else
        heap_fd = memfd_create("tootr-heap", MFD_CLOEXEC);
        if (heap_fd < 0 || ftruncate(heap_fd, HeapReserve) != 0) Fatal("cannot create shared heap backing");
        void* p = mmap(reinterpret_cast<void*>(HeapBase), HeapReserve, PROT_NONE,
                       MAP_SHARED | MAP_FIXED_NOREPLACE | MAP_NORESERVE, heap_fd, 0);
#endif
        if (p != reinterpret_cast<void*>(HeapBase)) ReserveFailed("cannot reserve heap");
#ifdef __linux__
        // (no transparent huge pages: the renderer imports guest pages into the GPU (userptr on amdgpu), and a huge
        // page split or merged invalidates the imports, pinned again at the next submission)
        if (!std::getenv("OOT_THP")) madvise(reinterpret_cast<void*>(HeapBase), HeapReserve, MADV_NOHUGEPAGE);
        else madvise(reinterpret_cast<void*>(HeapBase), HeapReserve, MADV_HUGEPAGE); // (shared memory gets huge pages only where asked for)
#endif
        heap_reserved = true;
    }
}

u32 SvcSetHeapSize(Cpu* c) {
    const u64 size = c->x[1];
    std::lock_guard lock{k_lock};
    if (size > HeapReserve || (size & 0xfff)) return ResultInvalidSize;
    for (const auto& [address, m] : stack_mappings)
        if (m.source < HeapBase + HeapReserve && m.source + m.size > HeapBase + size)
            return ResultInvalidCurrentMemory;
    ReserveHeap();
    // (Windows: the heap's new part stays reserved and becomes usable where the game first touches it - the game asks
    // for 9.4 GiB at once and all of it counted against the system's memory from then on, on a 16 GiB PC too.
    // OOT_HEAP_COMMIT=1: all at once, as before.)
#ifdef _WIN32
    static const bool lazy_heap = std::getenv("OOT_HEAP_COMMIT") == nullptr;
#else
    constexpr bool lazy_heap = false;
#endif
    if (size > heap_size) {
        if (!lazy_heap && mprotect(reinterpret_cast<void*>(HeapBase + heap_size), size - heap_size, PROT_READ | PROT_WRITE) != 0)
            return ResultOutOfResource;
    } else if (size < heap_size) {
        if (madvise(reinterpret_cast<void*>(HeapBase + size), heap_size - size, DiscardAdvice) != 0 ||
            mprotect(reinterpret_cast<void*>(HeapBase + size), heap_size - size, PROT_NONE) != 0)
            return ResultOutOfResource;
    }
    heap_size = size;
    if (lazy_heap) LazyCommitRange(reinterpret_cast<void*>(HeapBase), size);
    memory_regions_dirty = true;
    RT_LOG("memory: heap %llu MiB%s", (unsigned long long)(size >> 20), lazy_heap ? " (made usable as it is touched)" : "");
    c->x[1] = HeapBase;
    return ResultSuccess;
}

// MemoryInfo { u64 base, size; u32 state, attr, perm, ipc_refcount, device_refcount, pad; }
u32 SvcQueryMemory(Cpu* c) {
    const u64 addr = c->x[2];
    std::lock_guard lock{k_lock};
    if (memory_regions_dirty) {
    auto& regions = memory_regions;
    regions.clear();
    for (const auto& m : Modules()) regions.push_back({m.base, (m.size + 0xfff) & ~0xfffULL, 3, 5});
    // Split the heap at locked stack source ranges so SDK memory queries see the
    // correct permissions, and neighbouring free heap pages remain allocatable.
    std::vector<StackMapping> sources;
    for (const auto& [address, m] : stack_mappings) {
        regions.push_back({m.destination, m.size, 0xb, 3});
        sources.push_back(m);
    }
    std::sort(sources.begin(), sources.end(), [](auto& a, auto& b) { return a.source < b.source; });
    const auto normal_range = [&](u64 base, u64 size) {
        u64 cursor = base;
        for (const auto& m : sources) {
            if (!ContainsRange(base, size, m.source, m.size)) continue;
            if (m.source > cursor) regions.push_back({cursor, m.source - cursor, 5, 3});
            regions.push_back({m.source, m.size, 5, 0, 1}); // MemoryAttribute::Locked
            cursor = m.source + m.size;
        }
        if (cursor < base + size) regions.push_back({cursor, base + size - cursor, 5, 3});
    };
    normal_range(HeapBase, heap_size);
    regions.push_back({ArenaBase, ArenaSize, 0xb, 3});
    for (const auto& [base, size] : physical_mappings) normal_range(base, size);
    std::sort(regions.begin(), regions.end(), [](auto& a, auto& b) { return a.base < b.base; });
    memory_regions_dirty = false;
    }
    Region found{0, 0, 0, 0};
    const auto next = std::upper_bound(memory_regions.begin(), memory_regions.end(), addr,
        [](u64 address, const Region& region) { return address < region.base; });
    const u64 prev_end = next == memory_regions.begin() ? 0 : std::prev(next)->base + std::prev(next)->size;
    if (next != memory_regions.begin() && addr < std::prev(next)->base + std::prev(next)->size) {
        found = *std::prev(next);
    } else if (next != memory_regions.end()) {
        found = {prev_end, next->base - prev_end, 0, 0};
    } else {
        found = {prev_end, (1ULL << 39) - prev_end, 0, 0};
    }
    u8* out = reinterpret_cast<u8*>(c->x[0]);
    std::memset(out, 0, 0x28);
    std::memcpy(out, &found.base, 8);
    std::memcpy(out + 8, &found.size, 8);
    std::memcpy(out + 16, &found.state, 4);
    std::memcpy(out + 20, &found.attr, 4);
    std::memcpy(out + 24, &found.perm, 4);
    c->x[1] = 0;
    return ResultSuccess;
}

} // namespace

void CreateKernelEvent(u32* writable, u32* readable) {
    auto e = std::make_shared<KEvent>();
    e->kind = "event";
    std::lock_guard lock{k_lock};
    *writable = AddHandle(e);
    *readable = AddHandle(e);
}

void SignalKernelEvent(u32 handle) { SetEvent(handle, true); }
void ClearKernelEvent(u32 handle) { SetEvent(handle, false); }

#ifdef __linux__
// (development, OOT_KNOBS: "collapse=1") The game's memory that is in use is gathered into 2 MiB pages now, in every
// mapping of the heap and alias regions large enough to hold one: a test of what huge pages give, within one session.
void CollapseGuestMemory() {
    struct Range { u64 from, to; };
    std::vector<Range> ranges;
    if (FILE* f = std::fopen("/proc/self/maps", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, f)) {
            unsigned long long a = 0, b = 0; char perms[8] = {};
            if (std::sscanf(line, "%llx-%llx %7s", &a, &b, perms) != 3 || perms[0] != 'r') continue;
            const bool guest = (a >= HeapBase && a < HeapBase + HeapReserve) || (a >= AliasBase && a < AliasBase + AliasSize);
            if (guest) ranges.push_back({a, b});
        }
        std::fclose(f);
    }
    const u64 huge = 2ull << 20; u64 tried = 0, done = 0; std::map<int, u64> errors;
    const auto t0 = Clock::now();
    for (const Range& r : ranges) {
        const u64 from = (r.from + huge - 1) & ~(huge - 1), to = r.to & ~(huge - 1);
        if (to <= from) continue;
        madvise(reinterpret_cast<void*>(from), to - from, MADV_HUGEPAGE);
        for (u64 at = from; at < to; at += huge) {
            unsigned char in_core[512]; // (only where the game's memory is in use: an untouched stretch stays untouched)
            if (mincore(reinterpret_cast<void*>(at), huge, in_core) != 0) continue;
            u32 present = 0; for (unsigned char v : in_core) present += v & 1;
            if (present < 256) continue;
            ++tried;
            if (madvise(reinterpret_cast<void*>(at), huge, 25 /* MADV_COLLAPSE */) == 0) ++done; else ++errors[errno];
        }
    }
    RT_LOG("huge pages: %zu mappings, %llu stretches of 2 MiB in use, %llu gathered, in %.2f s", ranges.size(), (unsigned long long)tried, (unsigned long long)done,
           std::chrono::duration<double>(Clock::now() - t0).count());
    for (auto& [e, n] : errors) RT_LOG("huge pages: %llu refused with %s", (unsigned long long)n, std::strerror(e));
}
#endif

void InitializeKernel() {
#if OOT_ANONYMOUS_MEMORY
    void* p = mmap(reinterpret_cast<void*>(AliasBase), AliasSize, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | MAP_NORESERVE, -1, 0);
#else
    physical_fd = memfd_create("tootr-physical", MFD_CLOEXEC);
    if (physical_fd < 0 || ftruncate(physical_fd, AliasSize) != 0) Fatal("cannot create physical memory backing");
    void* p = mmap(reinterpret_cast<void*>(AliasBase), AliasSize, PROT_NONE,
                   MAP_SHARED | MAP_FIXED_NOREPLACE | MAP_NORESERVE, physical_fd, 0);
#endif
    if (p != reinterpret_cast<void*>(AliasBase)) ReserveFailed("cannot reserve the alias region");
#ifdef __linux__
    if (!std::getenv("OOT_THP")) madvise(reinterpret_cast<void*>(AliasBase), AliasSize, MADV_NOHUGEPAGE); // (as the heap's)
    else madvise(reinterpret_cast<void*>(AliasBase), AliasSize, MADV_HUGEPAGE);
#endif
    p = mmap(reinterpret_cast<void*>(StackBase), StackSize, PROT_NONE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | MAP_NORESERVE, -1, 0);
    if (p != reinterpret_cast<void*>(StackBase)) ReserveFailed("cannot reserve the stack region");
    ReserveHeap();
#ifdef __linux__
    if (std::getenv("OOT_KNOBS")) std::thread([] {
        std::atomic<long>& k = Knob("collapse", 0);
        for (;;) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); if (k.exchange(0)) CollapseGuestMemory(); }
    }).detach();
#endif
}

KThread* CreateMainThread(u64 stack_top) {
    auto t = std::make_shared<KThread>();
    t->kind = "thread";
    t->id = next_thread_id++;
    t->tlr = ArenaAlloc(0x200, 0x200);
    t->cpu = CreateCpu(stack_top, t->tlr);
    t->priority = 44;
    std::lock_guard lock{k_lock};
    t->handle = AddHandle(t);
    *reinterpret_cast<u32*>(t->tlr + 0x110) = t->handle;
    return t.get();
}

void ExitCurrentThread() { throw ThreadExit{}; }

} // namespace rt

using namespace rt;

void rt_svc(Cpu* c, u32 imm) {
    // Leave the core for the call; re-enter (possibly a new core after SetThreadCoreMask) after it.
    struct CoreYield {
        bool held = held_core >= 0;
        CoreYield() { svc_core = held_core; LeaveCore(); }
        ~CoreYield() { svc_core = -1; if (held) EnterCore(); }
    } core_yield;
    // OOT_SVC_TIME=<thread name prefix> (diagnostic): the wall time those threads spend in each system call, by the
    // call's number and its caller, the six longest every 5 s (what a thread that mostly waits is waiting in).
    static const char* svc_time = std::getenv("OOT_SVC_TIME");
    struct SvcTimed {
        bool on; std::array<u64, 9> key{}; std::chrono::steady_clock::time_point t0;
        SvcTimed(bool o, u32 i, Cpu* c) : on(o) {
            if (!on) return;
            key[0] = i; key[1] = c->x[30];
            // (the guest's callers: the frame-record chain from x29)
            u64 fp = c->x[29];
            for (int d = 2; d < 9 && fp && fp % 8 == 0 && fp >= 0x1000 && fp < (1ull << 47); ++d) {
                u64 next = 0, ret = 0;
                std::memcpy(&next, reinterpret_cast<void*>(fp), 8); std::memcpy(&ret, reinterpret_cast<void*>(fp + 8), 8);
                if (!ret) break;
                key[d] = ret;
                if (next <= fp) break;
                fp = next;
            }
            t0 = std::chrono::steady_clock::now();
        }
        ~SvcTimed() {
            if (!on) return;
            const auto now = std::chrono::steady_clock::now();
            static std::mutex m; static std::map<std::array<u64, 9>, std::pair<double, u64>> total; static auto at = now;
            std::lock_guard l{m};
            auto& e = total[key]; e.first += std::chrono::duration<double, std::milli>(now - t0).count(); ++e.second;
            if (now - at > std::chrono::seconds(5)) {
                static const bool by_calls = std::getenv("OOT_SVC_TIME_BY_CALLS") != nullptr; // (the most often called first, not the longest)
                std::vector<std::pair<double, std::array<u64, 9>>> top; for (auto& [k, v] : total) top.push_back({by_calls ? (double)v.second : v.first, k});
                std::sort(top.rbegin(), top.rend());
                for (size_t i = 0; i < top.size() && i < 14; ++i) {
                    std::string chain; char b[40];
                    for (int d = 1; d < 9 && top[i].second[d]; ++d) { std::snprintf(b, sizeof b, " %#llx", (unsigned long long)top[i].second[d]); chain += b; }
                    RT_LOG("svc time: %#llx: %.0f ms in 5 s, %llu calls, from%s", (unsigned long long)top[i].second[0], total[top[i].second].first, (unsigned long long)total[top[i].second].second, chain.c_str());
                }
                total.clear(); at = now;
            }
        }
    } svc_timed{svc_time && current_thread && [] { static thread_local int mine = -1; if (mine < 0) { char n[32] = {};
#ifdef __linux__
            pthread_getname_np(pthread_self(), n, sizeof n);
#endif
            mine = std::strncmp(n, svc_time, std::strlen(svc_time)) == 0; } return mine == 1; }(), imm, c};
    // OOT_GUEST_TIMELINE=<file> (diagnostic): every system call of every game thread that took 3 us or longer, in a
    // 100 ms window 30 s after the first call (OOT_GUEST_TIMELINE_AT=<s>: that long after; check what the game showed then), as "thread start-us end-us call caller callers..." lines.
    static const char* guest_timeline = std::getenv("OOT_GUEST_TIMELINE");
    struct SvcSpan {
        bool on = false; u32 imm; u64 chain[5]{}; std::chrono::steady_clock::time_point t0;
        static double At() { static const double at = std::getenv("OOT_GUEST_TIMELINE_AT") ? std::atof(std::getenv("OOT_GUEST_TIMELINE_AT")) : 30.0; return at; } // (seconds after the first call)
        static std::chrono::steady_clock::time_point Origin() { static const auto o = [] { const auto t = std::chrono::steady_clock::now();
            if (FILE* f = std::fopen(guest_timeline, "a")) { std::fprintf(f, "origin %lld\n", (long long)std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count() + (long long)(At() * 1e6)); std::fclose(f); }
            rt::guest_timeline_window_us.store((long long)std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count() + (long long)(At() * 1e6)); // (dispatch.cpp: the native calls of the same window)
            return t; }(); return o; }
        SvcSpan(bool wanted, u32 i, Cpu* c) : imm(i) {
            if (!wanted) return;
            t0 = std::chrono::steady_clock::now();
            const double at = std::chrono::duration<double>(t0 - Origin()).count();
            if (at < At() || at > At() + 0.1) { if (at > At() + 0.3) Flush(); return; }
            on = true; chain[0] = c->x[30]; chain[4] = i == 0x1a ? c->x[1] : c->x[0]; // (last: the address locked, unlocked or waited on)
            u64 fp = c->x[29];
            for (int d = 1; d < 4 && fp && fp % 8 == 0 && fp >= 0x1000 && fp < (1ull << 47); ++d) {
                u64 next = 0, ret = 0;
                std::memcpy(&next, reinterpret_cast<void*>(fp), 8); std::memcpy(&ret, reinterpret_cast<void*>(fp + 8), 8);
                if (!ret) break;
                chain[d] = ret;
                if (next <= fp) break;
                fp = next;
            }
        }
        static std::string& Mine() { static thread_local std::string lines; return lines; }
        static void Flush() {
            auto& lines = Mine(); if (lines.empty()) return;
            static std::mutex m; std::lock_guard l{m};
            if (FILE* f = std::fopen(guest_timeline, "a")) { std::fwrite(lines.data(), 1, lines.size(), f); std::fclose(f); }
            lines.clear();
        }
        ~SvcSpan() {
            if (!on) return;
            const auto now = std::chrono::steady_clock::now();
            const double a = std::chrono::duration<double, std::micro>(t0 - Origin()).count() - At() * 1e6, b = std::chrono::duration<double, std::micro>(now - Origin()).count() - At() * 1e6;
            if (b - a < 3 && imm != 0x1a && imm != 0x1b && imm != 0x35) return;
            char n[32] = {}, line[256];
#ifdef __linux__
            pthread_getname_np(pthread_self(), n, sizeof n);
#endif
            for (char& ch : n) if (ch == ' ') ch = '_';
            std::snprintf(line, sizeof line, "%s %.1f %.1f %#x %#llx %#llx %#llx %#llx %#llx\n", n[0] ? n : "?", a, b, imm, (unsigned long long)chain[0], (unsigned long long)chain[1],
                          (unsigned long long)chain[2], (unsigned long long)chain[3], (unsigned long long)chain[4]);
            Mine() += line;
        }
    } svc_span{guest_timeline && current_thread, imm, c};
    static const bool trace = std::getenv("OOT_TRACE_SVC") != nullptr;
    if (trace)
        std::fprintf(stderr, "[svc] %#x(%#llx, %#llx, %#llx, %#llx) from %s\n", imm, (unsigned long long)c->x[0],
                     (unsigned long long)c->x[1], (unsigned long long)c->x[2], (unsigned long long)c->x[3],
                     DescribeAddress(c->x[30]).c_str());
    u32 result = ResultSuccess;
    const u64 sync_arg = imm == 0x18 ? c->x[2] : c->x[imm == 0x1A ? 1 : 0]; // (hang report: handle count, mutex or key address, handle)
    if (imm >= 0x18 && imm <= 0x1D && current_thread) current_thread->NoteSync(imm | 0x100, sync_arg, 0, c->x[30]); // entry
    switch (imm) {
    case 0x01: result = SvcSetHeapSize(c); break;
    case 0x04: result = SvcMapMemory(c, true); break;
    case 0x05: result = SvcMapMemory(c, false); break;
    case 0x06: result = SvcQueryMemory(c); break;
    case 0x08: result = SvcCreateThread(c); break;
    case 0x09: result = SvcStartThread(c); break;
    case 0x0A: ExitCurrentThread(); break;
    case 0x0B: { // SleepThread
        const s64 ns = (s64)c->x[0];
        static const bool trace = std::getenv("OOT_SLEEP_TRACE") != nullptr;
        if (trace) { static std::mutex m; static std::map<std::pair<u64, s64>, u64> seen; static u64 n = 0; std::lock_guard l{m};
            ++seen[{c->x[30], ns < 1000000 ? ns : ns / 100000 * 100000}];
            if (++n % 3000 == 0) { for (auto& [k, v] : seen) if (v > 20) RT_LOG("sleep %.4f ms from %s: %llu", k.second / 1e6, DescribeAddress(k.first).c_str(), (unsigned long long)v); seen.clear(); } }
        if (ns <= 0) std::this_thread::yield();
        else {
#ifdef __linux__
            // (the game's job system waits for its workers in a loop of two yields and a 20 microsecond sleep, main +
            // 0x7a478; Linux rounds a sleep up by the thread's timer slack, 50 microseconds, so a turn takes 75. Making
            // the sleeps exact - OOT_TIMER_SLACK_NS=1000 - changes no frame rate and wakes the thread three times as often: left as the system has it)
            static thread_local bool set = false;
            if (!set) { set = true; if (const char* e = std::getenv("OOT_TIMER_SLACK_NS")) prctl(PR_SET_TIMERSLACK, std::strtoul(e, nullptr, 10), 0, 0, 0); }
#endif
            rt::SleepNs(ns); // (exact on Windows too: platform.h)
        }
        return;
    }
    case 0x0C: { // GetThreadPriority
        std::lock_guard lock{k_lock};
        auto t = std::dynamic_pointer_cast<KThread>(GetObject((u32)c->x[1]));
        c->x[1] = t ? (u64)t->priority : 44;
        break;
    }
    case 0x0D: { // SetThreadPriority
        std::lock_guard lock{k_lock};
        if (auto t = std::dynamic_pointer_cast<KThread>(GetObject((u32)c->x[0]))) { t->priority = (s32)c->x[1]; ApplyThreadPriority(t.get()); }
        break;
    }
    // Cores: games index per-core scratch buffers by the current processor, so every thread
    // reports its own ideal core (-2 = process default, core 0).
    case 0x0E: { // GetThreadCoreMask(handle) -> ideal core, affinity mask
        std::lock_guard lock{k_lock};
        auto t = std::dynamic_pointer_cast<KThread>(GetObject((u32)c->x[2]));
        c->x[1] = t ? (u64)(u32)std::max(t->core, 0) : 0;
        c->x[2] = t ? (1ULL << std::max(t->core, 0)) : 1;
        break;
    }
    case 0x0F: { // SetThreadCoreMask(handle, ideal core, affinity mask)
        std::lock_guard lock{k_lock};
        if (auto t = std::dynamic_pointer_cast<KThread>(GetObject((u32)c->x[0]))) {
            const s32 ideal = (s32)c->x[1];
            const u64 mask = c->x[2];
            if (ideal >= 0) t->core = ideal;
            else if (ideal == -2) t->core = 0;
            if (mask && !(mask >> std::max(t->core, 0) & 1)) t->core = __builtin_ctzll(mask);
            if (mask) t->affinity = mask;
            static const bool trace = std::getenv("OOT_THREAD_TRACE") != nullptr;
            if (trace) RT_LOG("thread %u core mask: ideal %d mask %#llx -> core %d", t->id, ideal, (unsigned long long)mask, t->core);
        }
        break;
    }
    case 0x10: c->x[0] = (u64)CurrentCore(); return; // GetCurrentProcessorNumber
    case 0x11: result = SetEvent((u32)c->x[0], true); break;
    case 0x12: case 0x17: result = SetEvent((u32)c->x[0], false); break;
    case 0x16: { // CloseHandle
        std::lock_guard lock{k_lock};
        handles.erase((u32)c->x[0]);
        break;
    }
    case 0x18: result = SvcWaitSynchronization(c); break;
    case 0x19: { // CancelSynchronization
        std::lock_guard lock{k_lock};
        if (auto t = std::dynamic_pointer_cast<KThread>(GetObject((u32)c->x[0]))) {
            t->cancel_wait = true;
            t->cancels++; t->cancelled_by = current_thread ? current_thread->id : 0; t->cancel_lr = c->x[30]; t->cancel_time = Clock::now();
            t->NoteSync(0x219, t->cancelled_by, t->cancel_wait, c->x[30]); // (received: by thread, flag)
            NoteThreadEvent(t->id, "cancelled by thread %llu (lr %#llx)", (unsigned long long)(current_thread ? current_thread->id : 0), (unsigned long long)c->x[30]);
        }
        NotifySync();
        break;
    }
    case 0x1A: result = SvcArbitrateLock(c); break;
    case 0x1B: result = SvcArbitrateUnlock(c); break;
    case 0x1C: result = SvcWaitProcessWideKeyAtomic(c); break;
    case 0x1D: result = SvcSignalProcessWideKey(c); break;
    case 0x1E: c->x[0] = rt_cntpct(); return;
    case 0x24: c->x[1] = 0x51; break; // GetProcessId
    case 0x25: { // GetThreadId
        std::lock_guard lock{k_lock};
        auto t = std::dynamic_pointer_cast<KThread>(GetObject((u32)c->x[1]));
        if (!t) { result = ResultInvalidHandle; break; }
        c->x[1] = t->id;
        break;
    }
    case 0x26: // Break
        Fatal("guest Break(reason %#llx, %#llx, %#llx) from %s", (unsigned long long)c->x[0],
              (unsigned long long)c->x[1], (unsigned long long)c->x[2], DescribeAddress(c->x[30]).c_str());
    case 0x27: { // OutputDebugString
        std::fprintf(stderr, "[guest] %.*s\n", (int)c->x[1], reinterpret_cast<const char*>(c->x[0]));
        break;
    }
    case 0x29: result = SvcGetInfo(c); break;
    case 0x2C: result = SvcMapPhysicalMemory(c, true); break;
    case 0x2D: result = SvcMapPhysicalMemory(c, false); break;
    case 0x34: result = SvcWaitForAddress(c); break;
    case 0x35: result = SvcSignalToAddress(c); break;
    case 0x36: break; // SynchronizePreemptionState
    case 0x45: result = SvcCreateEvent(c); break;
    default:
        Fatal("SVC %#x reached in %s (lr %s): this SDK path needs a native implementation", imm,
              DescribeAddress(c->pc).c_str(), DescribeAddress(c->x[30]).c_str());
    }
    c->x[0] = result;
    if (trace) std::fprintf(stderr, "[svc]   -> %#x, x1=%#llx x2=%#llx\n", result, (unsigned long long)c->x[1], (unsigned long long)c->x[2]);
    if (imm >= 0x18 && imm <= 0x1D && current_thread) current_thread->NoteSync(imm, sync_arg, result, c->x[30]);
}
