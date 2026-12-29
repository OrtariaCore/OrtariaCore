/* Windows build only: see ../../ds4_win.h */
#pragma once
#include "../../ds4_win.h"
/* The part of the interface of Linux that cuda/qwen4/ngram.cpp uses, and not one line of the header of Linux: names, and shapes of our own. */
#define IORING_SETUP_SQPOLL 2u
#define IORING_FEAT_SQPOLL_NONFIXED 128u
#define IORING_SQ_NEED_WAKEUP 1u
#define IORING_ENTER_GETEVENTS 1u
#define IORING_ENTER_SQ_WAKEUP 2u
#define IORING_OFF_SQ_RING 0ll
#define IORING_OFF_CQ_RING 0x8000000ll
#define IORING_OFF_SQES 0x10000000ll
#define IORING_OP_READ 22
#define IOSQE_ASYNC 16u
struct io_uring_sqe { uint8_t opcode, flags; int32_t fd; uint64_t off, addr; uint32_t len; uint64_t user_data; };
struct io_uring_cqe { uint64_t user_data; int32_t res; uint32_t flags; };
struct ds4_win_sq_offsets { uint32_t head, tail, ring_mask, flags, array; };
struct ds4_win_cq_offsets { uint32_t head, tail, ring_mask, cqes; };
struct io_uring_params { uint32_t sq_entries, cq_entries, flags, sq_thread_idle, features; struct ds4_win_sq_offsets sq_off; struct ds4_win_cq_offsets cq_off; };
