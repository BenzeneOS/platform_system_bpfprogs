/*
 * Observatory per-UID CPU bucket accounting
 *
 * Copyright (C) 2026 The Android Open Source Project
 *
 * This program is free software; you can redistribute it and/or
 * modify it under the terms of the GNU General Public License version
 * 2 as published by the Free Software Foundation.
 */

#include <errno.h>
#include <linux/bpf.h>
#include <stdint.h>

#include <bpf/bpf_helpers.h>

#include <android_bpf_defs.h>
#include <bpf_observatorycpu.h>
#include <private/android_filesystem_config.h>

DEFINE_BPF_MAP_GRW(cpu_bucket_map, LRU_HASH, observatory_cpu_bucket_key_t, uint64_t,
                   OBSERVATORY_CPU_MAX_BUCKETS, AID_SYSTEM)
DEFINE_BPF_MAP_GWO(last_monotonic_ns_map, PERCPU_ARRAY, uint32_t, uint64_t, 1, AID_SYSTEM)
// Successful insertions are counted monotonically. Userspace re-arms next_pressure_at_map after
// draining based on the number of entries still resident in cpu_bucket_map.
DEFINE_BPF_MAP_GRW(total_new_entries_map, ARRAY, uint32_t, uint64_t, 1, AID_SYSTEM)
DEFINE_BPF_MAP_GRW(next_pressure_at_map, ARRAY, uint32_t, uint64_t, 1, AID_SYSTEM)
DEFINE_BPF_MAP_GRW(dropped_runtime_ns_map, ARRAY, uint32_t, uint64_t, 1, AID_SYSTEM)
DEFINE_BPF_RINGBUF(pressure_events, uint64_t, 4096, AID_ROOT, AID_SYSTEM, 0660);

static __always_inline void note_new_entry(void) {
    const uint32_t zero = 0;
    uint64_t* total = bpf_total_new_entries_map_lookup_elem(&zero);
    uint64_t* next_pressure = bpf_next_pressure_at_map_lookup_elem(&zero);
    if (total == NULL || next_pressure == NULL) return;

    // The v1 BPF instruction set supports atomic XADD but not its return value. Reloading after
    // the increment is sufficient: every insertion checks >= target and the CAS coalesces races.
    __sync_fetch_and_add(total, 1);
    uint64_t new_total = *total;
    const uint64_t target = *next_pressure;
    if (target == OBSERVATORY_CPU_PRESSURE_DISABLED || new_total < target) return;

    // At most one CPU publishes the high-water event. If the tiny ring buffer is unexpectedly
    // full, restore the target so a later insertion retries instead of silently losing the signal.
    if (__sync_val_compare_and_swap(next_pressure, target,
                                    OBSERVATORY_CPU_PRESSURE_DISABLED) != target) {
        return;
    }
    if (bpf_pressure_events_output(&new_total) != 0) {
        __sync_val_compare_and_swap(next_pressure, OBSERVATORY_CPU_PRESSURE_DISABLED, target);
    }
}

static __always_inline void add_runtime(uint32_t uid, uint64_t bucket, uint64_t runtime_ns) {
    observatory_cpu_bucket_key_t key = {
            .bucket = bucket,
            .uid = uid,
            .padding = 0,
    };
    uint64_t* value = bpf_cpu_bucket_map_lookup_elem(&key);
    if (value != NULL) {
        __sync_fetch_and_add(value, runtime_ns);
        return;
    }

    // Another CPU can create the key between lookup and update.
    if (bpf_cpu_bucket_map_update_elem(&key, &runtime_ns, BPF_NOEXIST) == 0) {
        note_new_entry();
    } else {
        value = bpf_cpu_bucket_map_lookup_elem(&key);
        if (value != NULL) __sync_fetch_and_add(value, runtime_ns);
    }
}

DEFINE_BPF_PROG("raw_tracepoint/sched_switch", AID_ROOT, AID_SYSTEM,
                raw_tracepoint_sched_switch)(uint64_t* args) {
    const int ALLOW = 1;
    const uint32_t zero = 0;
    uint64_t* previous_monotonic_ns = bpf_last_monotonic_ns_map_lookup_elem(&zero);
    if (previous_monotonic_ns == NULL) return ALLOW;

    const uint64_t now_monotonic_ns = bpf_ktime_get_ns();
    const uint64_t now_boot_ns = bpf_ktime_get_boot_ns();
    const uint64_t start_monotonic_ns = *previous_monotonic_ns;
    // sched_switch executes before current changes, so these helpers describe the outgoing task.
    // Using helpers instead of dereferencing raw task_struct arguments also works on kernels that
    // enforce lockdown and deliberately hide tracefs event metadata from userspace.
    const uint64_t pid_tgid = bpf_get_current_pid_tgid();
    const int32_t current_pid = pid_tgid & 0xffffffff;
    *previous_monotonic_ns = now_monotonic_ns;

    // The first switch on a CPU and switches out of the idle task do not represent attributable
    // task runtime. CLOCK_MONOTONIC does not advance during suspend, so a resume cannot turn time
    // spent asleep into apparent CPU use.
    if (start_monotonic_ns == 0 || current_pid == 0 || now_monotonic_ns <= start_monotonic_ns) {
        return ALLOW;
    }

    const uint64_t uid_gid = bpf_get_current_uid_gid();
    if (uid_gid == (uint64_t)-EINVAL) return ALLOW;
    const uint32_t uid = uid_gid & 0xffffffff;

    uint64_t remaining_ns = now_monotonic_ns - start_monotonic_ns;
    uint64_t segment_end_ns = now_boot_ns;

    // Scheduling slices are normally far shorter than a bucket. Splitting also handles a lone
    // runnable task crossing bucket boundaries. The final clause preserves, rather than drops, an
    // exceptionally long slice.
#pragma unroll
    for (int i = 0; i < 32; i++) {
        if (remaining_ns == 0 || segment_end_ns == 0) break;
        const uint64_t bucket = (segment_end_ns - 1) / OBSERVATORY_CPU_BUCKET_NS;
        const uint64_t bucket_start_ns = bucket * OBSERVATORY_CPU_BUCKET_NS;
        const uint64_t available_ns = segment_end_ns - bucket_start_ns;
        const uint64_t runtime_ns = remaining_ns < available_ns ? remaining_ns : available_ns;
        add_runtime(uid, bucket, runtime_ns);
        remaining_ns -= runtime_ns;
        segment_end_ns -= runtime_ns;
    }
    // Clamped, not folded, so no bucket exceeds its own width. The remainder is counted.
    if (remaining_ns != 0 && segment_end_ns != 0) {
        const uint64_t bucket = (segment_end_ns - 1) / OBSERVATORY_CPU_BUCKET_NS;
        const uint64_t available_ns = segment_end_ns - bucket * OBSERVATORY_CPU_BUCKET_NS;
        const uint64_t attributed_ns = remaining_ns < available_ns ? remaining_ns : available_ns;
        add_runtime(uid, bucket, attributed_ns);
        if (remaining_ns > attributed_ns) {
            const uint32_t zero = 0;
            uint64_t* dropped = bpf_dropped_runtime_ns_map_lookup_elem(&zero);
            if (dropped != NULL) __sync_fetch_and_add(dropped, remaining_ns - attributed_ns);
        }
    }

    (void)args;
    return ALLOW;
}

LICENSE("GPL");
