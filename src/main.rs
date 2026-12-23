use dlmalloc::GlobalDlmalloc;
use pocket_moe::format::ModelFile;
use pocket_moe::generate::Generator;
use pocket_moe::model::Model;
use pocket_moe::server::{Config, check_address};
use pocket_moe::text::{ReplyParser, Text, Thinking};
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{self, Error, ErrorKind};
use std::net::TcpListener;
use std::path::Path;
use std::process::ExitCode;

/// The allocator of musl returns blocks to the kernel after each step, and then gets new empty pages.
/// But dlmalloc fills large zeroed blocks, so an attention cache would use all its memory at the start.
struct Allocator;

const LARGE: usize = 4 << 20;

// SAFETY: the size selects the same allocator for `alloc` and `dealloc`.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { if layout.size() < LARGE { GlobalDlmalloc.alloc(layout) } else { System.alloc(layout) } }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        unsafe { if layout.size() < LARGE { GlobalDlmalloc.alloc_zeroed(layout) } else { System.alloc_zeroed(layout) } }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { if layout.size() < LARGE { GlobalDlmalloc.dealloc(ptr, layout) } else { System.dealloc(ptr, layout) } }
    }
}

#[global_allocator]
static ALLOCATOR: Allocator = Allocator;

const USAGE: &str = "usage: pocket-moe pack <weights-dir> <model-file>
       pocket-moe serve <model-file> [options]
       pocket-moe bench <model-file> <token-file>... [options]
       pocket-moe bench --kernels
       pocket-moe screen

options:
  --context <tokens>   longest chat, default 16384
  --chats <count>      chats that stay in memory, default 4
  --cache-mb <MB>      memory for experts, default 1500
  --host <address>     default 127.0.0.1
  --port <port>        default 8765
  --api-key <key>      clients must send this key. Another host than 127.0.0.1 needs it.";

struct Options {
    files: Vec<String>,
    context: usize,
    chats: usize,
    cache_mb: usize,
    host: String,
    port: u16,
    api_key: Option<String>,
}

impl Options {
    fn parse(args: &[&str]) -> Option<Options> {
        let mut o = Options {
            files: vec![],
            context: 16384,
            chats: 4,
            cache_mb: 1500,
            host: "127.0.0.1".into(),
            port: 8765,
            api_key: None,
        };
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            if !arg.starts_with("--") {
                o.files.push(arg.to_string());
                continue;
            }
            let value = args.next()?;
            match *arg {
                "--context" => o.context = value.parse().ok()?,
                "--chats" => o.chats = value.parse().ok().filter(|n| *n > 0)?,
                "--cache-mb" => o.cache_mb = value.parse().ok()?,
                "--host" => o.host = value.to_string(),
                "--port" => o.port = value.parse().ok()?,
                "--api-key" => o.api_key = Some(value.to_string()),
                _ => return None,
            }
        }
        (!o.files.is_empty()).then_some(o)
    }

    fn model(&self) -> io::Result<Model> {
        Model::open(self.files[0].as_ref(), self.context, self.cache_mb * 1_000_000)
    }
}

fn serve(options: Options) -> io::Result<()> {
    let invalid = |message| Error::new(ErrorKind::InvalidInput, message);
    check_address(&options.host, options.api_key.as_deref()).map_err(invalid)?;
    let path = Path::new(&options.files[0]);
    let text = Text::new(&ModelFile::open(path)?.tokenizer()?).map_err(invalid)?;
    let listener = TcpListener::bind((options.host.as_str(), options.port))?;
    let mut generator = Generator::new(options.model()?, options.chats, Some(path.with_extension("state")));
    println!("ready: http://{}:{}", options.host, options.port);
    let config = Config { api_key: options.api_key };
    pocket_moe::server::serve(listener, config, &mut |chat, emit| {
        let prompt = text.render(&chat.messages, &chat.tools, chat.thinking).map_err(invalid)?;
        let mut parser = ReplyParser::new(&text, &chat.tools, chat.thinking != Thinking::Off);
        let reply = generator.run(&prompt, &mut parser, &chat.sampling, emit)?;
        if !chat.keep {
            generator.replace_last_first();
        }
        Ok(reply)
    });
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["pack", dir, out] => pocket_moe::pack::pack(Path::new(dir), Path::new(out)),
        ["bench", "--kernels"] => {
            pocket_moe::bench::kernels();
            Ok(())
        }
        ["screen"] => pocket_moe::screen::run(8765),
        [command @ ("serve" | "bench"), ref rest @ ..] => match Options::parse(rest) {
            Some(options) if command == "serve" => serve(options),
            Some(options) if options.files.len() > 1 => {
                options.model().and_then(|model| pocket_moe::bench::model(&model, &options.files[1..]))
            }
            _ => return usage(),
        },
        _ => return usage(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn usage() -> ExitCode {
    eprintln!("{USAGE}");
    ExitCode::from(2)
}
