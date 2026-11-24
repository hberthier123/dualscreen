#include "retina_photo.h"
#include <string.h>
#if defined(__APPLE__)
#include <AudioToolbox/AudioToolbox.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <os/workgroup.h>

_Static_assert(sizeof(retina_interval_token) >= sizeof(os_workgroup_join_token_s), "token too small");
_Static_assert(_Alignof(retina_interval_token) >= _Alignof(os_workgroup_join_token_s), "token misaligned");

void *retina_interval_create(const char *name) {
    if (__builtin_available(macOS 11.0, *)) {
        return (void *)AudioWorkIntervalCreate(name, OS_CLOCK_MACH_ABSOLUTE_TIME, NULL);
    }
    return NULL;
}

void retina_interval_destroy(void *interval) {
    if (interval) os_release(interval);
}

int retina_interval_join(void *interval, retina_interval_token *token) {
    if (!interval) return -1;
    if (__builtin_available(macOS 11.0, *)) {
        return os_workgroup_join((os_workgroup_t)interval, (os_workgroup_join_token_t)token);
    }
    return -1;
}

void retina_interval_leave(void *interval, retina_interval_token *token) {
    if (!interval) return;
    if (__builtin_available(macOS 11.0, *)) {
        os_workgroup_leave((os_workgroup_t)interval, (os_workgroup_join_token_t)token);
    }
}

int retina_interval_begin(void *interval, uint64_t deadline_ns, retina_interval_token *token) {
    if (!interval) return -1;
    if (__builtin_available(macOS 11.0, *)) {
        // Two encoders (two sessions) may begin their bursts at the same moment.
        static mach_timebase_info_data_t base;
        static dispatch_once_t once;
        dispatch_once(&once, ^{ mach_timebase_info(&base); });
        int failed = os_workgroup_join((os_workgroup_t)interval, (os_workgroup_join_token_t)token);
        if (failed) return failed;
        const uint64_t now = mach_absolute_time();
        failed = os_workgroup_interval_start((os_workgroup_interval_t)interval, now, now + deadline_ns * base.denom / base.numer, NULL);
        if (failed) os_workgroup_leave((os_workgroup_t)interval, (os_workgroup_join_token_t)token);
        return failed;
    }
    return -1;
}

void retina_interval_end(void *interval, retina_interval_token *token) {
    if (!interval) return;
    if (__builtin_available(macOS 11.0, *)) {
        (void)os_workgroup_interval_finish((os_workgroup_interval_t)interval, NULL);
        os_workgroup_leave((os_workgroup_t)interval, (os_workgroup_join_token_t)token);
    }
}
#else
void *retina_interval_create(const char *name) { return NULL; }
void retina_interval_destroy(void *interval) {}
int retina_interval_join(void *interval, retina_interval_token *token) { return -1; }
void retina_interval_leave(void *interval, retina_interval_token *token) {}
int retina_interval_begin(void *interval, uint64_t deadline_ns, retina_interval_token *token) { return -1; }
void retina_interval_end(void *interval, retina_interval_token *token) {}
#endif
