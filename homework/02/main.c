#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Keep a reusable token buffer so strtof can validate the entire number. */
static int read_token(char **buffer, size_t *capacity) {
    size_t length = 0;
    int c = getchar();
    while (isspace(c)) c = getchar();
    while (c != EOF && !isspace(c)) {
        if (length + 1 >= *capacity) {
            if (*capacity > SIZE_MAX / 2) return 0;
            size_t next = *capacity ? *capacity * 2 : 32;
            char *larger = (char *)realloc(*buffer, next);
            if (larger == NULL) return 0;
            *buffer = larger;
            *capacity = next;
        }
        (*buffer)[length++] = (char)c;
        c = getchar();
    }
    if (length == 0) return 0;
    (*buffer)[length] = '\0';
    return 1;
}

int main(void) {
    size_t capacity = 0;
    char *token = NULL;
    char *end;
    if (!read_token(&token, &capacity)) {
        fprintf(stderr, "ERROR: cannot read array length\n");
        free(token);
        return 0;
    }
    errno = 0;
    uintmax_t count = strtoumax(token, &end, 10);
    if (token[0] == '-' || *end != '\0' || errno == ERANGE || count > SIZE_MAX / sizeof(float)) {
        fprintf(stderr, "ERROR: invalid array length\n");
        free(token);
        return 0;
    }
    size_t n = (size_t)count;
    float *values = n ? (float *)malloc(n * sizeof(*values)) : NULL;
    if (n && !values) {
        fprintf(stderr, "ERROR: cannot allocate array\n");
        free(token);
        return 0;
    }
    for (size_t i = 0; i < n; ++i) {
        int ok = read_token(&token, &capacity);
        if (ok) {
            values[i] = strtof(token, &end);
            ok = *end == '\0' && isfinite(values[i]);
        }
        if (!ok) {
            fprintf(stderr, "ERROR: invalid array element\n");
            free(token);
            free(values);
            return 0;
        }
    }
    free(token);

    for (size_t limit = n; limit > 1; --limit) {
        int swapped = 0;
        for (size_t j = 1; j < limit; ++j) {
            if (values[j - 1] > values[j]) {
                float previous = values[j - 1];
                values[j - 1] = values[j];
                values[j] = previous;
                swapped = 1;
            }
        }
        if (!swapped) break;
    }

    for (size_t i = 0; i < n; ++i) {
        printf("%s%.6e", i ? " " : "", values[i]);
    }
    putchar('\n');
    free(values);
    return 0;
}
