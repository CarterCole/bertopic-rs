//! Consensus topics on the 20 Newsgroups benchmark: build them from several saved runs
//! (the `newsgroups` example's `runs/*.json`, one per seed), or compare two builds.
//!
//! ```text
//! cargo run --release -p bertopic-rs --example consensus -- build DERIVED NAME RUN[,RUN...] [EMBEDDINGS]
//! cargo run --release -p bertopic-rs --example consensus -- compare DERIVED NAME_A NAME_B
//! ```
//!
//! `build` reads `DERIVED/docs.json` and `DERIVED/runs/RUN.json` for each run, builds the
//! consensus topics with the default parameters, describes them (CountVectorizer with
//! English stop words, class-based TF-IDF, and the mean of `DERIVED/EMBEDDINGS.json` if
//! given), and writes `DERIVED/consensus/NAME.json`. The recipe in each content address
//! is the runs' pipeline and the parameters, without the seeds. `compare` matches two
//! builds' topics by core overlap.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use bertopic::consensus::{ConsensusParams, ConsensusTopic, DescribeOptions, consensus_topics, describe, match_consensus};
use bertopic::vectorizers::{ClassTfidf, CountVectorizer, StopWords};
use bertopic::{Error, Matrix, Result, Topic};

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Other(format!("{}: {e}", path.display())))?;
    Ok(serde_json::from_str(&text)?)
}

fn read_matrix(path: &Path) -> Result<Matrix> {
    let h = read_json(path)?;
    let e = &h["embeddings"];
    let (rows, cols) = (e["rows"].as_u64().unwrap_or(0) as usize, e["cols"].as_u64().unwrap_or(0) as usize);
    let file = path.parent().unwrap_or(Path::new(".")).join(e["f32_file"].as_str().unwrap_or_default());
    let bytes = std::fs::read(&file).map_err(|err| Error::Other(format!("{}: {err}", file.display())))?;
    let data: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    Matrix::new(rows, cols, data)
}

fn build(derived: &Path, name: &str, runs: &[String], embeddings: Option<&str>) -> Result<()> {
    let d = read_json(&derived.join("docs.json"))?;
    let docs: Vec<String> = serde_json::from_value(d["docs"].clone())?;
    let labels: Vec<usize> = serde_json::from_value(d["labels"].clone())?;
    let label_names: Vec<String> = serde_json::from_value(d["label_names"].clone())?;
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let mut topics: Vec<Vec<Topic>> = Vec::new();
    let mut pipeline = String::new();
    for run in runs {
        let r = read_json(&derived.join("runs").join(format!("{run}.json")))?;
        topics.push(serde_json::from_value(r["topics"].clone())?);
        let imp = r["impl"].as_str().unwrap_or("?").to_string();
        if pipeline.is_empty() {
            pipeline = imp;
        } else if pipeline != imp {
            return Err(Error::Param(format!("runs from different pipelines: {pipeline} and {imp}")));
        }
    }
    let params = ConsensusParams::default();
    let recipe = format!(
        "20 Newsgroups (docs.json); bertopic-rs {pipeline}; UMAP 15 neighbours, 5 components, min_dist 0, cosine; \
         HDBSCAN min_cluster_size 10; consensus min_jaccard {} min_recurrence {} core_share {}",
        params.min_jaccard, params.min_recurrence, params.core_share
    );
    let mut cons = consensus_topics(&topics, &refs, &recipe, &params)?;
    let mut cv = CountVectorizer::default();
    cv.stop_words = StopWords::English;
    let emb = embeddings.map(|e| read_matrix(&derived.join(format!("{e}.json")))).transpose()?;
    let opts = DescribeOptions { embeddings: emb.as_ref(), recipe: &recipe, ..DescribeOptions::default() };
    describe(&mut cons, &refs, &mut cv, &mut ClassTfidf::new(), &opts)?;

    let covered: usize = cons.iter().map(|t| t.core.len()).sum();
    let assigned_per_run: Vec<usize> = topics.iter().map(|t| t.iter().filter(|&&x| x != -1).count()).collect();
    let purity = |t: &ConsensusTopic| {
        let mut c: BTreeMap<usize, usize> = BTreeMap::new();
        t.core.iter().for_each(|&i| *c.entry(labels[i]).or_insert(0) += 1);
        let (&lab, &top) = c.iter().max_by_key(|(_, v)| **v).expect("non-empty core");
        (lab, top as f64 / t.core.len() as f64)
    };
    let mean_purity = cons.iter().map(|t| purity(t).1 * t.core.len() as f64).sum::<f64>() / covered.max(1) as f64;
    let full = cons.iter().filter(|t| t.recurrence >= 1.0).count();
    println!(
        "{name}: {} runs of {pipeline}; {} consensus topics ({full} in every run), cores hold {covered} of {} posts ({:.0}%; the runs assign {:?}); core purity against the newsgroups {:.0}%",
        runs.len(),
        cons.len(),
        docs.len(),
        100.0 * covered as f64 / docs.len() as f64,
        assigned_per_run,
        100.0 * mean_purity
    );
    for t in cons.iter().take(12) {
        let (lab, p) = purity(t);
        let words: Vec<&str> = t.words.iter().take(8).map(|(w, _)| w.as_str()).collect();
        println!(
            "  {} {:>4} posts, in {:.0}% of runs, {:.0}% {}: {}",
            &t.id[..12],
            t.core.len(),
            100.0 * t.recurrence,
            100.0 * p,
            label_names[lab],
            words.join(" ")
        );
    }
    let out: Vec<serde_json::Value> = cons
        .iter()
        .map(|t| {
            serde_json::json!({
                "id": t.id,
                "core": t.core,
                "membership": t.membership,
                "recurrence": t.recurrence,
                "matched": t.matched,
                "words": t.words.iter().map(|(w, s)| serde_json::json!([w, s])).collect::<Vec<_>>(),
                "centroid": t.centroid,
                "anchors": t.anchors,
                "anchor_id": t.anchor_id,
            })
        })
        .collect();
    let dir = derived.join("consensus");
    std::fs::create_dir_all(&dir)?;
    let record = serde_json::json!({ "recipe": recipe, "runs": runs, "params": {
        "min_jaccard": params.min_jaccard, "min_recurrence": params.min_recurrence, "core_share": params.core_share },
        "topics": out });
    std::fs::write(dir.join(format!("{name}.json")), serde_json::to_string(&record)?)?;
    Ok(())
}

fn load(derived: &Path, name: &str) -> Result<Vec<ConsensusTopic>> {
    let r = read_json(&derived.join("consensus").join(format!("{name}.json")))?;
    let topics = r["topics"].as_array().cloned().unwrap_or_default();
    topics
        .iter()
        .map(|t| {
            Ok(ConsensusTopic {
                id: t["id"].as_str().unwrap_or_default().to_string(),
                core: serde_json::from_value(t["core"].clone())?,
                membership: serde_json::from_value(t["membership"].clone()).unwrap_or_default(),
                recurrence: t["recurrence"].as_f64().unwrap_or(0.0),
                matched: serde_json::from_value(t["matched"].clone())?,
                words: Vec::new(),
                centroid: serde_json::from_value(t["centroid"].clone())?,
                anchors: serde_json::from_value(t["anchors"].clone()).unwrap_or_default(),
                anchor_id: t["anchor_id"].as_str().map(String::from),
            })
        })
        .collect()
}

fn compare(derived: &Path, a_name: &str, b_name: &str) -> Result<()> {
    let (a, b) = (load(derived, a_name)?, load(derived, b_name)?);
    let ids_b: HashMap<&str, usize> = b.iter().enumerate().map(|(k, t)| (t.id.as_str(), k)).collect();
    let same_id = a.iter().filter(|t| ids_b.contains_key(t.id.as_str())).count();
    let m = match_consensus(&a, &b);
    let at = |th: f64| m.iter().filter(|x| x.is_some_and(|(_, j)| j >= th)).count();
    let posts = |th: f64| a.iter().zip(&m).filter(|(_, x)| x.is_some_and(|(_, j)| j >= th)).map(|(t, _)| t.core.len()).sum::<usize>();
    let total: usize = a.iter().map(|t| t.core.len()).sum();
    // Centroid agreement for matched pairs, when both have centroids.
    let cos: Vec<f64> = a
        .iter()
        .zip(&m)
        .filter_map(|(t, x)| {
            let (k, j) = (*x)?;
            if j < 0.5 {
                return None;
            }
            let (p, q) = (t.centroid.as_ref()?, b[k].centroid.as_ref()?);
            Some(p.iter().zip(q).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum())
        })
        .collect();
    println!("{a_name} ({} topics) against {b_name} ({} topics):", a.len(), b.len());
    let anchors_b: HashMap<&str, usize> = b.iter().enumerate().filter_map(|(k, t)| t.anchor_id.as_deref().map(|id| (id, k))).collect();
    let same_anchor = a.iter().filter(|t| t.anchor_id.as_deref().is_some_and(|id| anchors_b.contains_key(id))).count();
    println!("  identical content addresses: {same_id} by core, {same_anchor} by anchors");
    for th in [0.9, 0.8, 0.5] {
        println!(
            "  matched with core Jaccard >= {th}: {} topics ({:.0}%), holding {:.0}% of the core posts",
            at(th),
            100.0 * at(th) as f64 / a.len().max(1) as f64,
            100.0 * posts(th) as f64 / total.max(1) as f64
        );
    }
    if !cos.is_empty() {
        let mean = cos.iter().sum::<f64>() / cos.len() as f64;
        let min = cos.iter().cloned().fold(f64::MAX, f64::min);
        println!("  centroid cosine of the pairs matched at >= 0.5: mean {mean:.3}, lowest {min:.3}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize| args.get(i).cloned().ok_or_else(|| Error::Param("see the usage in examples/consensus.rs".into()));
    match arg(0)?.as_str() {
        "build" => {
            let derived = PathBuf::from(arg(1)?);
            let runs: Vec<String> = arg(3)?.split(',').map(String::from).collect();
            build(&derived, &arg(2)?, &runs, args.get(4).map(String::as_str))
        }
        "compare" => compare(&PathBuf::from(arg(1)?), &arg(2)?, &arg(3)?),
        other => Err(Error::Param(format!("unknown command {other:?}"))),
    }
}
