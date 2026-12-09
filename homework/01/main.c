#include <math.h>
#include <stdio.h>

static void print_root(float root) {
    printf("%.6f", root == 0.0f ? 0.0f : root);
}

int main(void) {
    float a, b, c;
    if (scanf("%f%f%f", &a, &b, &c) != 3 || !isfinite(a) || !isfinite(b) || !isfinite(c)) {
        fputs("ERROR: expected three finite coefficients\n", stderr);
        return 0;
    }

    if (a == 0.0f) {
        if (b == 0.0f) {
            puts(c == 0.0f ? "any" : "incorrect");
        } else {
            print_root(-c / b);
            putchar('\n');
        }
        return 0;
    }

    // Scale D by 2^(-2*scale) before multiplying. This keeps b*b and
    // 4*a*c in range even when the coefficients have very different sizes.
    int ea, eb, ec;
    float ma = frexpf(a, &ea);
    frexpf(b, &eb);
    float mc = frexpf(c, &ec);
    int product_scale = (ea + ec) / 2 + 1;
    int scale = eb;
    if (c != 0.0f && (b == 0.0f || product_scale > scale))
        scale = product_scale;

    float scaled_b = scalbnf(b, -scale);
    float scaled_c = scalbnf(mc, ea + ec + 2 - 2 * scale);
    float ac = ma * scaled_c;
    float d = fmaf(scaled_b, scaled_b, -ac) + fmaf(-ma, scaled_c, ac);
    if (d < 0.0f) {
        puts("imaginary");
    } else if (d == 0.0f) {
        print_root(scalbnf(-0.5f * scaled_b / ma, scale - ea));
        putchar('\n');
    } else {
        // Choose the sum without cancellation. The other root follows from x1*x2 = c/a.
        float q = -0.5f * (scaled_b + copysignf(sqrtf(d), b));
        float direct = scalbnf(q / ma, scale - ea);
        float other = scalbnf(mc / q, ec - scale);
        print_root(signbit(b) ? direct : other);
        putchar(' ');
        print_root(signbit(b) ? other : direct);
        putchar('\n');
    }
    return 0;
}
