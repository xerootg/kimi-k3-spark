use std::process::ExitCode;

fn main() -> ExitCode {
    match wl_cli::run_from_env() {
        Ok(output) => {
            if !output.is_empty() {
                println!("{output}");
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("weight-link: {err}");
            ExitCode::FAILURE
        }
    }
}
