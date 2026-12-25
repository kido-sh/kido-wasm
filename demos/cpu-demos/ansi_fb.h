/*
 * Shared 24-bit Truecolor Unicode half-block framebuffer & timing utilities
 * for Darwin ARM64 multi-core CPU terminal demos.
 *
 * Copyright (c) 2026 The kido authors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef KIDO_ANSI_FB_H
#define KIDO_ANSI_FB_H

#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/sysctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_demo_stop = 0;

static void demo_handle_sigint(int sig) {
    (void)sig;
    g_demo_stop = 1;
}

static inline void demo_install_signals(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = demo_handle_sigint;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

static inline int demo_detect_cpus(void) {
    int ncpu = 1;
    size_t len = sizeof(ncpu);
    if (sysctlbyname("hw.ncpu", &ncpu, &len, NULL, 0) != 0 || ncpu < 1) {
        long sc = sysconf(_SC_NPROCESSORS_ONLN);
        ncpu = (sc > 0) ? (int)sc : 1;
    }
    if (ncpu > 64) ncpu = 64;
    return ncpu;
}

static inline double demo_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int demo_query_ansi_term_size(int *out_cols, int *out_rows) {
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) return 0;
    struct termios saved;
    if (tcgetattr(STDIN_FILENO, &saved) != 0) return 0;
    struct termios raw = saved;
    raw.c_lflag &= (tcflag_t)~(ICANON | ECHO);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) != 0) return 0;

    static const char q18[] = "\x1b[18t";
    (void)write(STDOUT_FILENO, q18, sizeof(q18) - 1u);

    char buf[64];
    size_t len = 0;
    struct pollfd pfd;
    pfd.fd = STDIN_FILENO;
    pfd.events = POLLIN;
    while (len + 1 < sizeof(buf)) {
        int pr = poll(&pfd, 1, len == 0 ? 40 : 12);
        if (pr <= 0 || !(pfd.revents & POLLIN)) break;
        ssize_t n = read(STDIN_FILENO, buf + len, sizeof(buf) - 1u - len);
        if (n <= 0) break;
        len += (size_t)n;
        buf[len] = '\0';
        if (strchr(buf, 't') != NULL) break;
    }

    (void)tcsetattr(STDIN_FILENO, TCSANOW, &saved);
    int r = 0, c = 0;
    const char *p = strstr(buf, "\x1b[8;");
    if (p && sscanf(p, "\x1b[8;%d;%dt", &r, &c) == 2 && c >= 24 && r >= 10) {
        *out_cols = c;
        *out_rows = r;
        struct winsize ws;
        memset(&ws, 0, sizeof(ws));
        ws.ws_col = (unsigned short)c;
        ws.ws_row = (unsigned short)r;
        (void)ioctl(STDOUT_FILENO, TIOCSWINSZ, &ws);
        return 1;
    }
    return 0;
}

static inline void demo_detect_term_size(int *out_cols, int *out_rows, int max_cols, int max_rows) {
    int cols = 80;
    int rows = 24;
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col >= 24 && ws.ws_row >= 10) {
        cols = ws.ws_col;
        rows = ws.ws_row;
    } else if (!demo_query_ansi_term_size(&cols, &rows)) {
        const char *env_c = getenv("COLUMNS");
        const char *env_r = getenv("LINES");
        int ec = env_c ? atoi(env_c) : 0;
        int er = env_r ? atoi(env_r) : 0;
        if (ec >= 24) cols = ec;
        if (er >= 10) rows = er;
    }
    if (cols > max_cols) cols = max_cols;
    if (rows > max_rows) rows = max_rows;
    *out_cols = cols;
    *out_rows = rows;
}

typedef struct {
    int width;
    int height; /* must be even (2 pixels per terminal cell row) */
    uint8_t *rgb;
    char *out_buf;
    size_t out_cap;
} ansi_fb_t;

static inline int ansi_fb_init(ansi_fb_t *fb, int cols, int pixel_rows) {
    if (pixel_rows < 8) pixel_rows = 8;
    pixel_rows &= ~1;
    fb->width = cols;
    fb->height = pixel_rows;
    fb->rgb = (uint8_t *)calloc((size_t)cols * (size_t)pixel_rows * 3u, 1u);
    /* Worst-case ~44 bytes per cell + header/footer lines. */
    fb->out_cap = (size_t)cols * (size_t)(pixel_rows / 2) * 48u + 4096u;
    fb->out_buf = (char *)malloc(fb->out_cap);
    if (!fb->rgb || !fb->out_buf) {
        free(fb->rgb);
        free(fb->out_buf);
        fb->rgb = NULL;
        fb->out_buf = NULL;
        return -1;
    }
    return 0;
}

static inline void ansi_fb_free(ansi_fb_t *fb) {
    free(fb->rgb);
    free(fb->out_buf);
    fb->rgb = NULL;
    fb->out_buf = NULL;
}

static inline char *ansi_append_u8(char *p, uint8_t v) {
    if (v >= 100) {
        *p++ = (char)('0' + (v / 100));
        v = (uint8_t)(v % 100);
        *p++ = (char)('0' + (v / 10));
        *p++ = (char)('0' + (v % 10));
    } else if (v >= 10) {
        *p++ = (char)('0' + (v / 10));
        *p++ = (char)('0' + (v % 10));
    } else {
        *p++ = (char)('0' + v);
    }
    return p;
}

static inline char *ansi_append_str(char *p, const char *s) {
    size_t n = strlen(s);
    memcpy(p, s, n);
    return p + n;
}

static inline void ansi_fb_write_all(const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(STDOUT_FILENO, buf + off, len - off);
        if (n <= 0) break;
        off += (size_t)n;
    }
}

static inline void ansi_fb_begin_screen(void) {
    static const char seq[] = "\x1b[?25l\x1b[2J\x1b[H";
    ansi_fb_write_all(seq, sizeof(seq) - 1u);
}

static inline void ansi_fb_end_screen(void) {
    static const char seq[] = "\x1b[0m\x1b[?25h\n";
    ansi_fb_write_all(seq, sizeof(seq) - 1u);
}

/*
 * Present RGB framebuffer using pure 7-bit ASCII 24-bit Truecolor background
 * spaces (`\x1b[48;2;R;G;Bm `) with 2x vertical box-filter supersampling.
 * Pure 7-bit output renders cleanly even over XNU's 7-bit /dev/console serial
 * TTY (which strips high bits of UTF-8 block glyphs) and cuts serial TX by 2x.
 */
static inline char *ansi_append_clipped(char *p, const char *s, int max_cols) {
    int vis = 0;
    while (*s) {
        if (*s == '\x1b' && s[1] == '[') {
            *p++ = *s++;
            *p++ = *s++;
            while (*s && !((*s >= '@' && *s <= '~'))) {
                *p++ = *s++;
            }
            if (*s) *p++ = *s++;
            continue;
        }
        if (vis >= max_cols) break;
        *p++ = *s++;
        vis++;
    }
    return p;
}

static inline void ansi_fb_present(const ansi_fb_t *fb, const char *header, const char *footer) {
    char *p = fb->out_buf;
    p = ansi_append_str(p, "\x1b[H\x1b[0m");
    if (header && header[0]) {
        p = ansi_append_clipped(p, header, fb->width);
        p = ansi_append_str(p, "\x1b[0m\x1b[K\r\n");
    }

    const int w = fb->width;
    const int h = fb->height;
    for (int y = 0; y < h; y += 2) {
        const uint8_t *row_top = fb->rgb + (size_t)y * (size_t)w * 3u;
        const uint8_t *row_bot = fb->rgb + (size_t)(y + 1) * (size_t)w * 3u;
        int prev_br = -1, prev_bg = -1, prev_bb = -1;
        for (int x = 0; x < w; x++) {
            uint8_t br = (uint8_t)(((unsigned)row_top[x * 3 + 0] + (unsigned)row_bot[x * 3 + 0]) >> 1);
            uint8_t bg = (uint8_t)(((unsigned)row_top[x * 3 + 1] + (unsigned)row_bot[x * 3 + 1]) >> 1);
            uint8_t bbl = (uint8_t)(((unsigned)row_top[x * 3 + 2] + (unsigned)row_bot[x * 3 + 2]) >> 1);

            if (br != prev_br || bg != prev_bg || bbl != prev_bb) {
                p = ansi_append_str(p, "\x1b[48;2;");
                p = ansi_append_u8(p, br);
                *p++ = ';';
                p = ansi_append_u8(p, bg);
                *p++ = ';';
                p = ansi_append_u8(p, bbl);
                *p++ = 'm';
                prev_br = br;
                prev_bg = bg;
                prev_bb = bbl;
            }
            *p++ = ' ';
        }
        p = ansi_append_str(p, "\x1b[0m\r\n");
    }

    if (footer && footer[0]) {
        p = ansi_append_str(p, "\x1b[0m");
        p = ansi_append_clipped(p, footer, fb->width);
        p = ansi_append_str(p, "\x1b[0m\x1b[K");
    }
    ansi_fb_write_all(fb->out_buf, (size_t)(p - fb->out_buf));
}

#endif /* KIDO_ANSI_FB_H */
