use anyhow::{anyhow, Context, Result};
use cargo_metadata::{Metadata, MetadataCommand};
use clap::{ArgAction, Parser};
use lsp_types as lsp;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use url::Url;
use walkdir::WalkDir;

#[derive(Parser, Debug)]
#[command(about = "Build a function call graph using rust-analyzer (LSP)")]
struct Opts {
    /// Output file path (default: function_call_graph.dot)
    #[arg(
        short,
        long,
        value_name = "PATH",
        default_value = "function_call_graph.dot"
    )]
    output: PathBuf,

    /// Output format: dot | mermaid
    #[arg(
        short = 'f',
        long = "format",
        value_name = "FMT",
        default_value = "dot"
    )]
    format: String,

    /// Max traversal depth from each discovered function (0 = only roots). Omit for unlimited.
    #[arg(long = "max-depth")]
    max_depth: Option<usize>,

    /// Include calls to code outside the current workspace
    #[arg(long = "include-external", action = ArgAction::SetTrue)]
    include_external: bool,

    /// Verbose logging
    #[arg(short, long, action = ArgAction::SetTrue)]
    verbose: bool,
}

/// Minimal JSON-RPC over stdio to talk to rust-analyzer.
struct LspProc {
    child: std::process::Child,
    out: BufReader<std::process::ChildStdout>,
    inp: std::process::ChildStdin,
    next_id: u64,
}

impl LspProc {
    fn spawn_ra(ra_cmd: &str, workspace_folders: Vec<(String, Url)>) -> Result<Self> {
        let mut child = Command::new(ra_cmd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| {
                format!("failed to start `{}`. Is rust-analyzer installed?", ra_cmd)
            })?;

        let inp = child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?;
        let out = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
        let mut this = Self {
            child,
            out: BufReader::new(out),
            inp,
            next_id: 1,
        };

        // Initialize
        let wf: Vec<lsp::WorkspaceFolder> = workspace_folders
            .into_iter()
            .map(|(name, uri)| lsp::WorkspaceFolder { name, uri })
            .collect();

        let init_params = lsp::InitializeParams {
            process_id: None,
            root_path: None,
            root_uri: None, // modern servers prefer workspaceFolders
            initialization_options: None,
            capabilities: lsp::ClientCapabilities::default(),
            trace: None,
            workspace_folders: Some(wf),
            client_info: Some(lsp::ClientInfo {
                name: "cargo-functioncallgraph".into(),
                version: Some("0.1".into()),
            }),
            locale: None,
        };
        let init_id = this.send_request("initialize", &init_params)?;
        let init_resp: Value = this.read_response(init_id)?;
        let _init_res: lsp::InitializeResult = serde_json::from_value(init_resp)
            .context("server returned unexpected initialize result")?;

        // Send initialized notification
        this.send_notification("initialized", &lsp::InitializedParams {})?;

        Ok(this)
    }

    fn send_request<P: serde::Serialize>(&mut self, method: &str, params: &P) -> Result<u64> {
        let id = self.next_id;
        self.next_id += 1;
        let body = json!({"jsonrpc":"2.0","id": id, "method": method, "params": params});
        self.write_message(&body)?;
        Ok(id)
    }

    fn send_notification<P: serde::Serialize>(&mut self, method: &str, params: &P) -> Result<()> {
        let body = json!({"jsonrpc":"2.0","method": method, "params": params});
        self.write_message(&body)
    }

    fn write_message(&mut self, v: &Value) -> Result<()> {
        let s = serde_json::to_string(v)?;
        write!(self.inp, "Content-Length: {}\r\n\r\n{}", s.len(), s)?;
        self.inp.flush()?;
        Ok(())
    }

    fn read_response(&mut self, expect_id: u64) -> Result<Value> {
        loop {
            let v = self.read_message()?;
            // If it's a response with matching id, return it; otherwise ignore notifications.
            if let Some(id) = v.get("id") {
                if id == &json!(expect_id) {
                    if let Some(err) = v.get("error") {
                        return Err(anyhow!("LSP error: {}", err));
                    }
                    if let Some(res) = v.get("result") {
                        return Ok(res.clone());
                    } else {
                        return Err(anyhow!("malformed response (no result)"));
                    }
                }
            }
            // else: it's either a notification or a response for another (we serialize requests, so ignore)
        }
    }

    fn read_message(&mut self) -> Result<Value> {
        // Read headers
        let mut content_length: Option<usize> = None;
        loop {
            let mut line = String::new();
            let n = self.out.read_line(&mut line)?;
            if n == 0 {
                return Err(anyhow!("EOF from rust-analyzer"));
            }
            let line_trim = line.trim_end_matches(['\r', '\n']);
            if line_trim.is_empty() {
                break;
            }
            if let Some(rest) = line_trim.strip_prefix("Content-Length:") {
                content_length = Some(rest.trim().parse()?);
            }
            // ignore other headers
        }
        let len = content_length.ok_or_else(|| anyhow!("missing Content-Length"))?;
        let mut buf = vec![0u8; len];
        self.out.read_exact(&mut buf)?;
        let v: Value = serde_json::from_slice(&buf)?;
        Ok(v)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct NodeKey {
    uri: Url,
    line: u32,
    character: u32,
    name: String,
}

impl NodeKey {
    fn label(&self) -> String {
        let path = self
            .uri
            .to_file_path()
            .ok()
            .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()))
            .unwrap_or_else(|| self.uri.to_string());
        format!("{}\\n{}:{}", self.name, path, self.line + 1)
    }
}

fn main() -> Result<()> {
    let opts = Opts::parse();
    if opts.verbose {
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    }

    // 1) Cargo metadata to discover workspace crates + roots
    let metadata = MetadataCommand::new()
        .no_deps()
        .exec()
        .context("failed to read cargo metadata (run from a Cargo project root)")?;
    let workspace_roots: Vec<PathBuf> = metadata
        .packages
        .iter()
        .filter(|p| metadata.workspace_members.contains(&p.id))
        .map(|p| {
            PathBuf::from(&p.manifest_path)
                .parent()
                .unwrap()
                .to_path_buf()
        })
        .collect();
    if workspace_roots.is_empty() {
        return Err(anyhow!("no workspace roots found"));
    }

    let workspace_uris: Vec<(String, Url)> = workspace_roots
        .iter()
        .map(|p| {
            let name = p
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| p.display().to_string());
            let uri = Url::from_file_path(p)
                .map_err(|_| anyhow!("invalid path for URI: {}", p.display()))
                .unwrap();
            (name, uri)
        })
        .collect();

    // 2) Spawn rust-analyzer LSP
    let ra_cmd = std::env::var("RA_BINARY").unwrap_or_else(|_| "rust-analyzer".into());
    let mut lsp = LspProc::spawn_ra(&ra_cmd, workspace_uris.clone())?;

    // 3) Open all .rs files in the workspace and collect functions via Document Symbols
    let mut rs_files: Vec<PathBuf> = vec![];
    for root in &workspace_roots {
        for entry in WalkDir::new(root).into_iter().filter_map(|e| e.ok()) {
            let p = entry.path();
            if p.is_file() && p.extension().map(|e| e == "rs").unwrap_or(false) {
                // Skip target/ directories
                if p.components().any(|c| c.as_os_str() == "target") {
                    continue;
                }
                rs_files.push(p.to_path_buf());
            }
        }
    }

    // Helper to check whether a URI is inside the workspace
    let ws_dirs: Vec<PathBuf> = workspace_roots.clone();
    let in_workspace = |u: &Url| -> bool {
        if let Ok(p) = u.to_file_path() {
            ws_dirs.iter().any(|root| p.starts_with(root))
        } else {
            false
        }
    };

    // Open documents and request symbols
    #[derive(Clone)]
    struct FuncInfo {
        uri: Url,
        pos: lsp::Position,
        name: String,
    }
    let mut funcs: Vec<FuncInfo> = vec![];

    for file in &rs_files {
        let text = fs::read_to_string(file).with_context(|| format!("read {}", file.display()))?;
        let uri = Url::from_file_path(file)
            .map_err(|_| anyhow!("bad file URI for {}", file.display()))?;

        // didOpen
        let item = lsp::TextDocumentItem {
            uri: uri.clone(),
            language_id: "rust".into(),
            version: 1,
            text: text.clone(),
        };
        lsp.send_notification(
            "textDocument/didOpen",
            &lsp::DidOpenTextDocumentParams {
                text_document: item,
            },
        )?;

        // documentSymbol
        let ds_params = lsp::DocumentSymbolParams {
            text_document: lsp::TextDocumentIdentifier { uri: uri.clone() },
            work_done_progress_params: lsp::WorkDoneProgressParams::default(),
            partial_result_params: lsp::PartialResultParams::default(),
        };
        let ds_id = lsp.send_request("textDocument/documentSymbol", &ds_params)?;
        let ds_val: Value = lsp.read_response(ds_id)?;

        // Response can be nested DocumentSymbol or flat SymbolInformation
        if let Ok(lsp::DocumentSymbolResponse::Nested(symbols)) =
            serde_json::from_value::<lsp::DocumentSymbolResponse>(ds_val.clone())
        {
            collect_funcs_from_document_symbols(&symbols, &mut funcs, &uri);
        } else if let Ok(lsp::DocumentSymbolResponse::Flat(infos)) =
            serde_json::from_value::<lsp::DocumentSymbolResponse>(ds_val)
        {
            for si in infos {
                if matches!(si.kind, lsp::SymbolKind::FUNCTION | lsp::SymbolKind::METHOD) {
                    funcs.push(FuncInfo {
                        uri: si.location.uri.clone(),
                        pos: si.selection_range.start,
                        name: si.name.clone(),
                    });
                }
            }
        }
    }

    // 4) For each function, prepare call hierarchy and traverse outgoing calls
    let mut nodes: HashMap<NodeKey, usize> = HashMap::new();
    let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();

    for f in &funcs {
        // prepareCallHierarchy for function definition position
        let prep = lsp::CallHierarchyPrepareParams {
            text_document: lsp::TextDocumentIdentifier { uri: f.uri.clone() },
            position: f.pos,
            work_done_progress_params: Default::default(),
        };
        let id = lsp.send_request("textDocument/prepareCallHierarchy", &prep)?;
        let resp_val: Value = lsp.read_response(id)?;
        let items: Vec<lsp::CallHierarchyItem> =
            serde_json::from_value(resp_val).unwrap_or_default();
        if items.is_empty() {
            continue;
        }

        for root in items {
            // BFS/DFS up to max_depth
            let mut queue: VecDeque<(lsp::CallHierarchyItem, usize)> = VecDeque::new();
            queue.push_back((root.clone(), 0));
            let mut seen: HashSet<(Url, lsp::Range, String)> = HashSet::new();

            while let Some((item, depth)) = queue.pop_front() {
                let key = NodeKey {
                    uri: item.uri.clone(),
                    line: item.range.start.line,
                    character: item.range.start.character,
                    name: item.name.clone(),
                };
                let from_id = *nodes.entry(key.clone()).or_insert_with(|| nodes.len());

                if let Some(maxd) = opts.max_depth {
                    if depth >= maxd {
                        continue;
                    }
                }

                let oc_params = lsp::CallHierarchyOutgoingCallsParams {
                    item: item.clone(),
                    work_done_progress_params: Default::default(),
                    partial_result_params: Default::default(),
                };
                let oc_id = lsp.send_request("callHierarchy/outgoingCalls", &oc_params)?;
                let oc_val: Value = lsp.read_response(oc_id)?;
                let outgoing: Vec<lsp::CallHierarchyOutgoingCall> =
                    serde_json::from_value(oc_val).unwrap_or_default();

                for call in outgoing {
                    let to = call.to.clone();
                    if !opts.include_external && !in_workspace(&to.uri) {
                        continue;
                    }
                    let to_key = NodeKey {
                        uri: to.uri.clone(),
                        line: to.range.start.line,
                        character: to.range.start.character,
                        name: to.name.clone(),
                    };
                    let to_id = *nodes.entry(to_key.clone()).or_insert_with(|| nodes.len());
                    edges.insert((from_id, to_id));

                    let id_tuple = (to.uri.clone(), to.range.clone(), to.name.clone());
                    if seen.insert(id_tuple) {
                        queue.push_back((to, depth + 1));
                    }
                }
            }
        }
    }

    // 5) Write graph
    match opts.format.as_str() {
        "mermaid" => write_mermaid(&opts.output, &nodes, &edges)?,
        _ => write_dot(&opts.output, &nodes, &edges)?,
    }

    eprintln!(
        "Wrote {} nodes / {} edges to {}",
        nodes.len(),
        edges.len(),
        opts.output.display()
    );
    Ok(())
}

fn collect_funcs_from_document_symbols(
    symbols: &Vec<lsp::DocumentSymbol>,
    out: &mut Vec<FuncInfo>,
    uri: &Url,
) {
    for s in symbols {
        if matches!(s.kind, lsp::SymbolKind::FUNCTION | lsp::SymbolKind::METHOD) {
            out.push(FuncInfo {
                uri: uri.clone(),
                pos: s.selection_range.start,
                name: s.name.clone(),
            });
        }
        if let Some(children) = &s.children {
            collect_funcs_from_document_symbols(children, out, uri);
        }
    }
}

fn write_dot(
    path: &Path,
    nodes: &HashMap<NodeKey, usize>,
    edges: &BTreeSet<(usize, usize)>,
) -> Result<()> {
    // Reverse map id->node
    let mut id_to_node: Vec<(&NodeKey, usize)> = nodes.iter().map(|(k, v)| (k, *v)).collect();
    id_to_node.sort_by_key(|(_, id)| *id);

    let mut s = String::new();
    s.push_str("digraph CallGraph {\n  node [shape=box];\n");
    for (k, id) in &id_to_node {
        let safe = format!("n{}", id);
        let label = k.label().replace('\"', "\\\"");
        s.push_str(&format!("  {} [label=\"{}\"];\n", safe, label));
    }
    for (a, b) in edges {
        s.push_str(&format!("  n{} -> n{};\n", a, b));
    }
    s.push_str("}\n");
    fs::write(path, s)?;
    Ok(())
}

fn write_mermaid(
    path: &Path,
    nodes: &HashMap<NodeKey, usize>,
    edges: &BTreeSet<(usize, usize)>,
) -> Result<()> {
    let mut id_to_node: Vec<(&NodeKey, usize)> = nodes.iter().map(|(k, v)| (k, *v)).collect();
    id_to_node.sort_by_key(|(_, id)| *id);
    let mut s = String::new();
    s.push_str("flowchart TD\n");
    for (k, id) in &id_to_node {
        let label = k.label().replace('"', "'");
        s.push_str(&format!("  n{}[\"{}\"]\n", id, label));
    }
    for (a, b) in edges {
        s.push_str(&format!("  n{} --> n{}\n", a, b));
    }
    fs::write(path, s)?;
    Ok(())
}
