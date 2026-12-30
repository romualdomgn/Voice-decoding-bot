#include <ctype.h>
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tinyasr.h"
#include "tinylid.h"

#define MAX_MODELS 128
#define MAX_LANGS 256
#define MAX_PATH_LEN 1024
#define LID_MAX_SECONDS 120

typedef struct {
    char lang[32];
    char file[128];
} LangEntry;

static int ascii_strcasecmp(const char *a, const char *b) {
    while (*a && *b) {
        int ca = tolower((unsigned char)*a);
        int cb = tolower((unsigned char)*b);
        if (ca != cb) return ca - cb;
        a++;
        b++;
    }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}

static int ascii_strncasecmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int ca = tolower((unsigned char)a[i]);
        int cb = tolower((unsigned char)b[i]);
        if (ca != cb || ca == 0) return ca - cb;
    }
    return 0;
}

static int ends_with(const char *s, const char *suffix) {
    size_t slen = strlen(s);
    size_t suflen = strlen(suffix);
    if (slen < suflen) return 0;
    return strcmp(s + slen - suflen, suffix) == 0;
}

static int cmp_model_names(const void *pa, const void *pb) {
    const char *a = (const char *)pa;
    const char *b = (const char *)pb;
    int a_pref = (strcmp(a, "en-ru-uk.tzf") == 0);
    int b_pref = (strcmp(b, "en-ru-uk.tzf") == 0);
    if (a_pref != b_pref) return b_pref - a_pref;
    return strcmp(a, b);
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);

    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t got = (sz > 0) ? fread(buf, 1, (size_t)sz, fp) : 0;
    fclose(fp);
    if (got != (size_t)sz) {
        free(buf);
        return NULL;
    }
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static uint32_t read_u32_le(const uint8_t b[4]) {
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
           ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

static int find_wav_data_chunk(FILE *fp, uint32_t *data_size) {
    uint8_t header[12];
    if (fread(header, 1, 12, fp) != 12) return 0;
    if (memcmp(header, "RIFF", 4) != 0 || memcmp(header + 8, "WAVE", 4) != 0) return 0;

    uint8_t chunk[8];
    while (fread(chunk, 1, 8, fp) == 8) {
        uint32_t size = read_u32_le(chunk + 4);
        if (memcmp(chunk, "data", 4) == 0) {
            *data_size = size;
            return 1;
        }
        long skip = (long)size + (size & 1U);
        if (fseek(fp, skip, SEEK_CUR) != 0) return 0;
    }
    return 0;
}

static void print_json_escaped(const char *s) {
    putchar('"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') {
            putchar('\\');
            putchar((char)c);
        } else if (c == '\n') {
            fputs("\\n", stdout);
        } else if (c == '\r') {
            fputs("\\r", stdout);
        } else if (c == '\t') {
            fputs("\\t", stdout);
        } else if (c < 0x20) {
            printf("\\u%04x", c);
        } else {
            putchar((char)c);
        }
    }
    putchar('"');
}

static int build_lang_map(const char *models_dir) {
    DIR *dir = opendir(models_dir);
    if (!dir) {
        perror("opendir");
        return 1;
    }

    char files[MAX_MODELS][128];
    size_t file_count = 0;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (ends_with(ent->d_name, ".tzf") && file_count < MAX_MODELS) {
            snprintf(files[file_count], sizeof(files[file_count]), "%.127s", ent->d_name);
            file_count++;
        }
    }
    closedir(dir);

    if (file_count == 0) {
        fprintf(stderr, "No .tzf models found in %s\n", models_dir);
        return 1;
    }
    qsort(files, file_count, sizeof(files[0]), cmp_model_names);

    char vad_path[MAX_PATH_LEN];
    char map_path[MAX_PATH_LEN];
    snprintf(vad_path, sizeof(vad_path), "%s/silero_vad.onnx", models_dir);
    snprintf(map_path, sizeof(map_path), "%s/lang_map.tsv", models_dir);

    FILE *out = fopen(map_path, "wb");
    if (!out) {
        perror("fopen lang_map.tsv");
        return 1;
    }

    char seen[MAX_LANGS][32];
    size_t seen_count = 0;
    char err[512];

    for (size_t i = 0; i < file_count; i++) {
        char tzf_path[MAX_PATH_LEN];
        snprintf(tzf_path, sizeof(tzf_path), "%s/%s", models_dir, files[i]);

        err[0] = '\0';
        tinyasr_models *m = tinyasr_load_file(tzf_path, vad_path, err, sizeof(err));
        if (!m) {
            fprintf(stderr, "Skipping %s: %s\n", files[i], err);
            continue;
        }

        uint32_t lc = tinyasr_lang_count(m);
        for (uint32_t j = 0; j < lc; j++) {
            const char *code = tinyasr_lang(m, j);
            if (!code || !code[0]) continue;

            int exists = 0;
            for (size_t k = 0; k < seen_count; k++) {
                if (ascii_strcasecmp(seen[k], code) == 0) {
                    exists = 1;
                    break;
                }
            }
            if (!exists && seen_count < MAX_LANGS) {
                snprintf(seen[seen_count], sizeof(seen[seen_count]), "%.31s", code);
                seen_count++;
                fprintf(out, "%s\t%s\n", code, files[i]);
                printf("%s -> %s\n", code, files[i]);
            }
        }
        tinyasr_free(m);
    }

    fclose(out);
    printf("Saved %zu languages to %s\n", seen_count, map_path);
    return 0;
}

static size_t load_lang_map(const char *models_dir, LangEntry *entries, size_t max_entries) {
    char map_path[MAX_PATH_LEN];
    snprintf(map_path, sizeof(map_path), "%s/lang_map.tsv", models_dir);

    FILE *fp = fopen(map_path, "rb");
    if (!fp) return 0;

    char line[256];
    size_t count = 0;
    while (count < max_entries && fgets(line, sizeof(line), fp)) {
        char *nl = strpbrk(line, "\r\n");
        if (nl) *nl = '\0';
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        if (!line[0] || !tab[1]) continue;
        snprintf(entries[count].lang, sizeof(entries[count].lang), "%.31s", line);
        snprintf(entries[count].file, sizeof(entries[count].file), "%.127s", tab + 1);
        count++;
    }
    fclose(fp);
    return count;
}

static const LangEntry *find_lang_entry(const LangEntry *entries, size_t count, const char *lang) {
    for (size_t i = 0; i < count; i++) {
        if (ascii_strcasecmp(entries[i].lang, lang) == 0) return &entries[i];
    }
    size_t qlen = strlen(lang);
    for (size_t i = 0; i < count; i++) {
        if (ascii_strncasecmp(entries[i].lang, lang, qlen) == 0 && entries[i].lang[qlen] == '-') {
            return &entries[i];
        }
    }
    return NULL;
}

static void drain_output(tinyasr_file *f) {
    const char *json;
    while ((json = tinyasr_file_next(f)) != NULL) {
        printf("{\"type\":\"chunk\",\"words\":%s}\n", json);
    }
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s --build-map <models_dir>\n"
            "  %s --models-dir <dir> --wav <16k_mono.wav> [--lang auto|<code>] [--beam 0|1|4] [--vocab-file <path>] [--no-para]\n",
            prog, prog);
}

int main(int argc, char **argv) {
    const char *models_dir = NULL;
    const char *wav_path = NULL;
    const char *req_lang = "auto";
    const char *vocab_path = NULL;
    uint32_t beam = 0;
    int no_para = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--build-map") == 0 && i + 1 < argc) {
            return build_lang_map(argv[i + 1]);
        } else if (strcmp(argv[i], "--models-dir") == 0 && i + 1 < argc) {
            models_dir = argv[++i];
        } else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav_path = argv[++i];
        } else if (strcmp(argv[i], "--lang") == 0 && i + 1 < argc) {
            req_lang = argv[++i];
        } else if (strcmp(argv[i], "--beam") == 0 && i + 1 < argc) {
            beam = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--vocab-file") == 0 && i + 1 < argc) {
            vocab_path = argv[++i];
        } else if (strcmp(argv[i], "--no-para") == 0) {
            no_para = 1;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!models_dir || !wav_path) {
        print_usage(argv[0]);
        return 1;
    }

    LangEntry entries[MAX_LANGS];
    size_t entry_count = load_lang_map(models_dir, entries, MAX_LANGS);
    if (entry_count == 0) {
        fprintf(stderr, "Failed to read %s/lang_map.tsv. Run --build-map first.\n", models_dir);
        return 1;
    }

    FILE *fp = fopen(wav_path, "rb");
    if (!fp) {
        perror("fopen wav");
        return 1;
    }

    uint32_t data_bytes = 0;
    if (!find_wav_data_chunk(fp, &data_bytes)) {
        fprintf(stderr, "Invalid WAV file or missing data chunk: %s\n", wav_path);
        fclose(fp);
        return 1;
    }
    long data_offset = ftell(fp);
    uint32_t total_samples = data_bytes / 2;

    char vad_path[MAX_PATH_LEN];
    snprintf(vad_path, sizeof(vad_path), "%s/silero_vad.onnx", models_dir);

    char detected_lang[32] = {0};
    float lang_prob = 1.0f;

    if (ascii_strcasecmp(req_lang, "auto") == 0) {
        char candidates[2048];
        size_t pos = 0;
        candidates[0] = '\0';
        for (size_t i = 0; i < entry_count; i++) {
            int written = snprintf(candidates + pos, sizeof(candidates) - pos,
                                   "%s%s", (i > 0) ? "," : "", entries[i].lang);
            if (written < 0 || pos + (size_t)written >= sizeof(candidates)) break;
            pos += (size_t)written;
        }

        char lid_path[MAX_PATH_LEN];
        snprintf(lid_path, sizeof(lid_path), "%s/tinylid.bin", models_dir);

        size_t lid_len = 0, vad_len = 0;
        uint8_t *lid_bytes = read_entire_file(lid_path, &lid_len);
        uint8_t *vad_bytes = read_entire_file(vad_path, &vad_len);
        if (!lid_bytes || !vad_bytes) {
            fprintf(stderr, "Failed to load tinylid.bin or silero_vad.onnx\n");
            free(lid_bytes);
            free(vad_bytes);
            fclose(fp);
            return 1;
        }

        TinylidModel *lid = tinylid_load(lid_bytes, lid_len);
        free(lid_bytes);
        if (!lid || tinylid_set_vad(lid, vad_bytes, vad_len) != 0) {
            fprintf(stderr, "Failed to initialize tinylid or VAD\n");
            free(vad_bytes);
            if (lid) tinylid_free(lid);
            fclose(fp);
            return 1;
        }
        free(vad_bytes);

        uint32_t max_lid_samples = LID_MAX_SECONDS * 16000U;
        uint32_t lid_samples = (total_samples < max_lid_samples) ? total_samples : max_lid_samples;
        int16_t *sbuf = (int16_t *)malloc((size_t)lid_samples * sizeof(int16_t));
        float *fbuf = (float *)malloc((size_t)lid_samples * sizeof(float));
        if (!sbuf || !fbuf) {
            fprintf(stderr, "Out of memory during LID\n");
            free(sbuf);
            free(fbuf);
            tinylid_free(lid);
            fclose(fp);
            return 1;
        }

        size_t got = fread(sbuf, sizeof(int16_t), lid_samples, fp);
        for (size_t i = 0; i < got; i++) {
            fbuf[i] = (float)sbuf[i] / 32768.0f;
        }
        free(sbuf);

        int32_t lid_rc = tinylid_detect(lid, fbuf, got, candidates,
                                        detected_lang, sizeof(detected_lang), &lang_prob);
        free(fbuf);
        tinylid_free(lid);

        if (lid_rc == 0) {
            printf("{\"type\":\"meta\",\"language\":\"\",\"prob\":0.0,\"model\":\"\",\"no_speech\":true}\n");
            fclose(fp);
            return 0;
        }
        if (lid_rc < 0) {
            fprintf(stderr, "tinylid_detect failed\n");
            fclose(fp);
            return 1;
        }
        req_lang = detected_lang;
    }

    const LangEntry *entry = find_lang_entry(entries, entry_count, req_lang);
    if (!entry) {
        fprintf(stderr, "Language '%s' is not in %s/lang_map.tsv\n", req_lang, models_dir);
        fclose(fp);
        return 1;
    }

    char tzf_path[MAX_PATH_LEN];
    char para_path[MAX_PATH_LEN];
    snprintf(tzf_path, sizeof(tzf_path), "%s/%s", models_dir, entry->file);
    snprintf(para_path, sizeof(para_path), "%s/tinypar.tpar", models_dir);

    char err[512] = {0};
    tinyasr_models *m = tinyasr_load_file(tzf_path, vad_path, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "tinyasr_load_file failed: %s\n", err);
        fclose(fp);
        return 1;
    }

    if (!no_para) {
        FILE *pf = fopen(para_path, "rb");
        if (pf) {
            fclose(pf);
            if (!tinyasr_set_para_file(m, para_path, err, sizeof(err))) {
                fprintf(stderr, "Warning: tinypar disabled (%s)\n", err);
            }
        }
    }

    tinyasr_file *f = tinyasr_file_new(m, entry->lang, beam, err, sizeof(err));
    if (!f) {
        fprintf(stderr, "tinyasr_file_new failed: %s\n", err);
        tinyasr_free(m);
        fclose(fp);
        return 1;
    }

    if (vocab_path) {
        size_t vlen = 0;
        uint8_t *vbuf = read_entire_file(vocab_path, &vlen);
        if (vbuf && vlen > 0) {
            tinyasr_file_set_context(f, (const char *)vbuf, NULL, NULL, 0.0f);
        }
        free(vbuf);
    }

    fputs("{\"type\":\"meta\",\"language\":", stdout);
    print_json_escaped(entry->lang);
    printf(",\"prob\":%.4f,\"model\":", lang_prob);
    print_json_escaped(entry->file);
    fputs(",\"no_speech\":false}\n", stdout);

    if (fseek(fp, data_offset, SEEK_SET) != 0) {
        perror("fseek wav");
        tinyasr_file_free(f);
        tinyasr_free(m);
        fclose(fp);
        return 1;
    }

    enum { CHUNK_SAMPLES = 16000 };
    int16_t sbuf[CHUNK_SAMPLES];
    float fbuf[CHUNK_SAMPLES];
    uint32_t remaining = total_samples;

    while (remaining > 0) {
        size_t want = (remaining < CHUNK_SAMPLES) ? remaining : CHUNK_SAMPLES;
        size_t got = fread(sbuf, sizeof(int16_t), want, fp);
        if (got == 0) break;
        for (size_t i = 0; i < got; i++) {
            fbuf[i] = (float)sbuf[i] / 32768.0f;
        }
        tinyasr_file_push(f, fbuf, got);
        drain_output(f);
        remaining -= (uint32_t)got;
    }

    tinyasr_file_finish(f);
    drain_output(f);

    fclose(fp);
    tinyasr_file_free(f);
    tinyasr_free(m);
    return 0;
}
