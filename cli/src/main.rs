//! ortariacore: the engine's own program.  The part in C, os/ortariacore.c, downloads and starts as it did in 1.2.1; what is here gives
//! the advice, the memory, the settings, the screens, and the same things as commands for other programs.
mod cli;
mod clip;
mod tui;

use base::native;

fn main() {
    native::exe(); // where we are now: an update moves us
    let args: Vec<String> = std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect();
    let code = match args.first().map(String::as_str) {
        Some(native::LAUNCH) => native::launch(&args[1..], base::i18n::pick("")),
        _ => cli::main(args),
    };
    std::process::exit(code);
}
