/*
 * JarvisPCMPlayer — tiny gapless macOS CoreAudio AudioQueue streaming player.
 * Reads raw signed 16-bit little-endian mono PCM from stdin and plays smoothly
 * in its own isolated AudioToolbox process (zero PortAudio conflict, zero gaps).
 *
 * Build: clang -O2 jarvis_pcm_player.c -o JarvisPCMPlayer -framework AudioToolbox
 * Usage: JarvisPCMPlayer [sample_rate_hz]   (default: 24000, range: 8000..96000)
 */

#include <AudioToolbox/AudioToolbox.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NUM_BUFFERS 6
#define MIN_START_BUFFERS 2

static volatile sig_atomic_t g_stop = 0;

typedef struct {
    AudioQueueRef queue;
    AudioQueueBufferRef free_bufs[NUM_BUFFERS];
    int free_count;
    int in_flight;
    int eof;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} PlayerState;

static void handle_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static void on_buffer_done(void *user_data, AudioQueueRef queue, AudioQueueBufferRef buf) {
    (void)queue;
    PlayerState *st = (PlayerState *)user_data;
    pthread_mutex_lock(&st->mu);
    if (st->free_count < NUM_BUFFERS) {
        st->free_bufs[st->free_count++] = buf;
    }
    if (st->in_flight > 0) {
        st->in_flight--;
    }
    pthread_cond_signal(&st->cv);
    pthread_mutex_unlock(&st->mu);
}

static void apply_fade_in(int16_t *samples, size_t count, size_t fade_samples) {
    size_t n = count < fade_samples ? count : fade_samples;
    if (n == 0) return;
    for (size_t i = 0; i < n; i++) {
        double gain = (double)i / (double)n;
        samples[i] = (int16_t)((double)samples[i] * gain);
    }
}

static void apply_fade_out(int16_t *samples, size_t count, size_t fade_samples) {
    size_t n = count < fade_samples ? count : fade_samples;
    if (n == 0) return;
    size_t start = count - n;
    for (size_t i = 0; i < n; i++) {
        double gain = (double)(n - 1 - i) / (double)n;
        samples[start + i] = (int16_t)((double)samples[start + i] * gain);
    }
}

static ssize_t read_full_or_eof(int fd, uint8_t *dst, size_t max_bytes, int *eof_out) {
    size_t total = 0;
    while (total < max_bytes && !g_stop) {
        ssize_t n = read(fd, dst + total, max_bytes - total);
        if (n > 0) {
            total += (size_t)n;
        } else if (n == 0) {
            *eof_out = 1;
            break;
        } else {
            *eof_out = 1;
            break;
        }
    }
    return (ssize_t)total;
}

int main(int argc, char *argv[]) {
    int sample_rate = 24000;
    if (argc >= 2) {
        int parsed = atoi(argv[1]);
        if (parsed < 8000 || parsed > 96000) {
            fprintf(stderr, "Invalid sample rate %s (expected 8000..96000)\n", argv[1]);
            return 64;
        }
        sample_rate = parsed;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    /* ~100 ms per buffer (even bytes for int16 mono). */
    size_t buf_samples = (size_t)(sample_rate / 10);
    size_t buf_bytes = buf_samples * sizeof(int16_t);
    size_t fade_samples = (size_t)(sample_rate / 200); /* 5 ms */

    AudioStreamBasicDescription fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.mSampleRate = (Float64)sample_rate;
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked;
    fmt.mBytesPerPacket = 2;
    fmt.mFramesPerPacket = 1;
    fmt.mBytesPerFrame = 2;
    fmt.mChannelsPerFrame = 1;
    fmt.mBitsPerChannel = 16;

    PlayerState st;
    memset(&st, 0, sizeof(st));
    pthread_mutex_init(&st.mu, NULL);
    pthread_cond_init(&st.cv, NULL);

    OSStatus err = AudioQueueNewOutput(&fmt, on_buffer_done, &st, NULL, NULL, 0, &st.queue);
    if (err != noErr || st.queue == NULL) {
        fprintf(stderr, "AudioQueueNewOutput failed (%d)\n", (int)err);
        pthread_cond_destroy(&st.cv);
        pthread_mutex_destroy(&st.mu);
        return 1;
    }

    for (int i = 0; i < NUM_BUFFERS; i++) {
        AudioQueueBufferRef b = NULL;
        err = AudioQueueAllocateBuffer(st.queue, (UInt32)buf_bytes, &b);
        if (err != noErr || b == NULL) {
            fprintf(stderr, "AudioQueueAllocateBuffer failed (%d)\n", (int)err);
            AudioQueueDispose(st.queue, true);
            pthread_cond_destroy(&st.cv);
            pthread_mutex_destroy(&st.mu);
            return 1;
        }
        st.free_bufs[st.free_count++] = b;
    }

    uint8_t carry = 0;
    int has_carry = 0;
    int started = 0;
    int is_first = 1;
    int eof = 0;
    int exit_code = 0;

    while (!eof && !g_stop) {
        pthread_mutex_lock(&st.mu);
        while (st.free_count == 0 && !g_stop) {
            pthread_cond_wait(&st.cv, &st.mu);
        }
        if (g_stop) {
            pthread_mutex_unlock(&st.mu);
            break;
        }
        AudioQueueBufferRef buf = st.free_bufs[--st.free_count];
        pthread_mutex_unlock(&st.mu);

        uint8_t *dst = (uint8_t *)buf->mAudioData;
        size_t offset = 0;
        if (has_carry) {
            dst[0] = carry;
            offset = 1;
            has_carry = 0;
        }

        ssize_t nread = read_full_or_eof(STDIN_FILENO, dst + offset, buf_bytes - offset, &eof);
        size_t total = offset + (nread > 0 ? (size_t)nread : 0);

        if (total & 1U) {
            carry = dst[total - 1];
            has_carry = 1;
            total -= 1;
        }

        if (total == 0) {
            pthread_mutex_lock(&st.mu);
            st.free_bufs[st.free_count++] = buf;
            pthread_mutex_unlock(&st.mu);
            break;
        }

        size_t samples = total / 2;
        int16_t *pcm = (int16_t *)buf->mAudioData;
        if (is_first) {
            apply_fade_in(pcm, samples, fade_samples);
            is_first = 0;
        }
        if (eof) {
            apply_fade_out(pcm, samples, fade_samples);
        }

        buf->mAudioDataByteSize = (UInt32)total;
        pthread_mutex_lock(&st.mu);
        st.in_flight++;
        pthread_mutex_unlock(&st.mu);

        err = AudioQueueEnqueueBuffer(st.queue, buf, 0, NULL);
        if (err != noErr) {
            fprintf(stderr, "AudioQueueEnqueueBuffer failed (%d)\n", (int)err);
            pthread_mutex_lock(&st.mu);
            if (st.in_flight > 0) st.in_flight--;
            pthread_mutex_unlock(&st.mu);
            exit_code = 1;
            break;
        }

        if (!started && (st.in_flight >= MIN_START_BUFFERS || eof)) {
            err = AudioQueueStart(st.queue, NULL);
            if (err != noErr) {
                fprintf(stderr, "AudioQueueStart failed (%d)\n", (int)err);
                exit_code = 1;
                break;
            }
            started = 1;
        }
    }

    if (g_stop) {
        if (started) {
            AudioQueueStop(st.queue, true);
        }
    } else if (started && exit_code == 0) {
        AudioQueueStop(st.queue, false);
        pthread_mutex_lock(&st.mu);
        while (st.in_flight > 0 && !g_stop) {
            pthread_cond_wait(&st.cv, &st.mu);
        }
        pthread_mutex_unlock(&st.mu);
        if (g_stop) {
            AudioQueueStop(st.queue, true);
        }
    }

    AudioQueueDispose(st.queue, true);
    pthread_cond_destroy(&st.cv);
    pthread_mutex_destroy(&st.mu);
    return exit_code;
}
