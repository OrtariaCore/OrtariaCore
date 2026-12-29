/* The first function of a program in C: UTF-8 arguments, then its main(), renamed by ds4_win_names.h. */
#define DS4_WIN_OWN_MAIN 1
#include "ds4_win.h"
char **ds4_win_arguments(int *n);
int ds4_win_user_main(int argc, char **argv);
int main(void) {
    int n = 0;
    ds4_win_begin();
    char **const v = ds4_win_arguments(&n);
    if (!v) { fputs("ds4: no memory\n", stderr); return 1; }
    return ds4_win_user_main(n, v);
}
