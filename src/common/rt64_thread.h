//
// RT64
//

#pragma once

#include <cstdint>
#include <string>

#if defined(__APPLE__)
extern "C" void *objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void *pool);
#endif

namespace RT64 {
    // [wcw fix] RAII drain of the calling thread's ObjC autorelease pool (Apple
    // only; a no-op elsewhere). Plume's Metal backend autoreleases command
    // buffers, encoders and descriptors on the calling thread; worker threads
    // that never drain their implicit pool retain every such object forever
    // (~4 MB/s of leaked command buffers sitting at the title screen, ending in
    // a crash when the pool finally drains at thread exit). Declaring this at
    // the top of a thread-loop body pops the pool at every iteration end,
    // including via continue/break/return. Stored Metal objects are safe:
    // plume retains everything it keeps past the creating call.
    struct AutoreleasePoolScope {
#if defined(__APPLE__)
        AutoreleasePoolScope() = default;
        void *pool = objc_autoreleasePoolPush();
        ~AutoreleasePoolScope() { objc_autoreleasePoolPop(pool); }
        AutoreleasePoolScope(const AutoreleasePoolScope &) = delete;
        AutoreleasePoolScope &operator=(const AutoreleasePoolScope &) = delete;
#endif
    };

    struct Thread {
        enum class Priority {
            Idle,
            Lowest,
            Low,
            Normal,
            High,
            Highest
        };

        static void setCurrentThreadName(const std::string &str);
        static void setCurrentThreadPriority(Priority priority);
        static void sleepMilliseconds(uint32_t millis);
    };
};