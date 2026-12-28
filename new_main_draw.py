"""EOS-Bench mission explorer for JSON instances and schedules.

With no inputs, open the packaged UTC examples in new_docs/explorer.
For a custom report, supply --scenario and --schedule or --schedule_dir.
No scheduler is run. The static site needs neither Python nor a backend.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import tempfile
import webbrowser
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE = Path(__file__).resolve().parent
DOCS = BASE / "docs"
DEMO = DOCS / "Scenario_S1_Sats20_M500_T0.5d_dist0.json"
SITE = BASE / "new_docs"
EXPLORER = SITE / "explorer"
OUTPUT = BASE / "new_draw"
ASSETS = ("style.css", "comparison.css", "difficulty.css", "globe.js",
          "comparison.js", "difficulty.js", "app.js")
METRICS = ("Γ_ao", "Γ_oc", "Γ_ti", "Γ_at", "Γ_te",
           "Λ_oc", "Λ_cs", "Λ_to", "Λ_ac", "Λ_ed")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_file(path, payload):
    revision = hashlib.sha256(payload).hexdigest()
    if not path.is_file() or digest(path) != revision:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with tmp:
                tmp.write(payload)
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return revision[:16]


def load_instance(path):
    if path.suffix.lower() != ".json":
        raise ValueError(f"Expected a JSON file, got {path}")
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def utc(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def scenario_data(path):
    data = load_instance(path)
    meta = data["metadata"]
    start = utc(meta["creation_time"])
    duration = float(meta["duration"])
    sats = data["satellites"]
    tasks = data["missions"]
    sid = {s["id"]: i for i, s in enumerate(sats)}
    tid = {t["id"]: i for i, t in enumerate(tasks)}
    if not sid or not tid or duration <= 0 or len(sid) != len(sats) or len(tid) != len(tasks):
        raise ValueError("Expected a positive horizon and non-empty, unique satellite and task IDs")
    fleet = []
    for sat in sats:
        cap=sat.get("maneuverability_capability") or {}
        sensors=(sat.get("observation_capability") or {}).get("sensors") or [{}]
        minimum=sensors[0].get("min_elevation_angle_deg")
        if minimum is None:
            minimum=(meta.get("extra") or {}).get("min_elevation_deg")
        fleet.append(dict(id=sat["id"],windows=0,
            inclination=sat.get("orbital_params", {}).get("inclination_deg"),
            type=cap.get("maneuverability_type"),minElevation=float(minimum or 0.0),
            limits=[cap.get("max_"+axis+"_angle_deg") for axis in ("roll","pitch","yaw")]))
    targets = []
    for t in tasks:
        loc = t["target_location"]
        targets.append(dict(id=t["id"], lon=loc["longitude"], lat=loc["latitude"],
                            minElevation=float(t["observation_requirement"].get("min_elevation_angle_deg") or 0),
                            priority=t["priority"], duration=t["observation_requirement"]["duration_s"],
                            altitude=loc.get("altitude_km",0),windows=0, satellites=0))
    # A bitset per task counts each spacecraft once without retaining angle arrays.
    observers = [0] * len(tasks)
    previews = [[] for _ in tasks]
    # Bound the exported data for large constellations. All windows contribute to counts.
    limit = max(1, min(100, 60000 // len(tasks)))
    for row in data.pop("observation_windows"):
        i, j = tid[row["mission_id"]], sid[row["satellite_id"]]
        n = 0
        for window in row["time_windows"]:
            begin = (utc(window["start_time"]) - start).total_seconds()
            end = (utc(window["end_time"]) - start).total_seconds()
            if end <= begin:
                continue
            n += 1
            item = (-begin, j, end)
            if len(previews[i]) < limit:
                heapq.heappush(previews[i], item)
            elif begin < -previews[i][0][0]:
                heapq.heapreplace(previews[i], item)
        if n:
            targets[i]["windows"] += n
            fleet[j]["windows"] += n
            observers[i] |= 1 << j
    for t, mask, preview in zip(targets, observers, previews):
        t["satellites"] = bin(mask).count("1")
        t["access"] = sorted([[-b, e, j] for b, j, e in preview])
    return dict(id=data.get("scenario_id", path.stem), name=path.stem, start=start.isoformat(), duration=duration,
                sats=fleet, tasks=targets, windows=sum(t["windows"] for t in targets),
                subsetSeed=(meta.get("extra") or {}).get("subset_seed"),
                distribution=(meta.get("extra") or {}).get("distribution")), sats, sid, tid


def run_label(path, scenario):
    name = path.stem.removeprefix("scheduler_").removeprefix(scenario + "_")
    name = re.sub(r"_wm[0-9a-f]{12}$", "", name)
    name = re.sub(r"^c\d+_", "", name)
    greedy = {"profit_first": "TP", "completion_first": "TCR",
              "timeliness_first": "TM", "balance_first": "BD"}
    for key, obj in greedy.items():
        if name == key + "_implicit":
            return "Greedy", obj
    m = re.fullmatch(r"(.+)_p([\d.]+)_c([\d.]+)_t([\d.]+)_b([\d.]+)(?:_.*)?", name)
    if not m:
        if name.startswith("ppo_"):
            return "PPO", ""
        return name.upper(), ""
    solver = m[1].upper()
    if solver.startswith("PPO_"):
        solver = "PPO"
    weights = tuple(map(float, m.groups()[1:]))
    obj = {(1,0,0,0): "TP", (0,1,0,0): "TCR", (0,0,1,0): "TM", (0,0,0,1): "BD",
           (.25,)*4: "ALL"}.get(weights, "/".join(m.groups()[1:]))
    return solver, obj


def attitude_samples(source, duration):
    """The scheduler stores the exposure slice, not the entire window."""
    if not isinstance(source,dict):
        return []
    axes = ("roll","pitch","yaw")
    if all(k+"_angles" in source for k in axes):
        columns = [source[k+"_angles"] for k in axes]
        if any(not isinstance(c,(list,tuple)) or len(c)!=duration for c in columns):
            return []
        samples = zip(*columns)
    elif all(k+"_angle" in source for k in axes):
        samples = [[source[k+"_angle"] for k in axes]]
    else:
        return []
    try:
        points = [[round(float(v),4) for v in row] for row in samples]
    except (ValueError,TypeError):
        return []
    return points if all(math.isfinite(v) for row in points for v in row) else []


def schedule_data(path, model, sid, tid, *, skip_other=False):
    data = load_instance(path)
    start = utc(model["start"])
    horizon = model["duration"]
    if (data.get("scenario_id") != model["id"] or utc(data["start_time"]) != start
            or utc(data["end_time"]) != start + timedelta(seconds=horizon)):
        if skip_other:
            return None
        raise ValueError(f"Scenario ID or planning interval mismatch: {path}")
    assignments, seen = [], set()
    attitudes = {}
    for a in data["assignments"]:
        if a["task_id"] not in tid or a["satellite_id"] not in sid:
            raise ValueError(f"Unknown task or satellite in {path}")
        t, s = tid[a["task_id"]], sid[a["satellite_id"]]
        begin = (utc(a["sat_start_time"])-start).total_seconds()
        end = (utc(a["sat_end_time"])-start).total_seconds()
        if not 0 <= begin < end <= horizon or t in seen:
            raise ValueError(f"Duplicate task or exposure outside horizon: {a['task_id']} in {path}")
        seen.add(t)
        assignments.append([t, s, begin, end, a.get("orbit_number")])
        samples = attitude_samples(a.get("sat_angles"),end-begin)
        if samples:
            attitudes[t] = samples
    if "unassigned_tasks" in data and set(data["unassigned_tasks"]) != {k for k,v in tid.items() if v not in seen}:
        raise ValueError(f"Task inventory mismatch: {path}")
    assignments.sort(key=lambda a:a[2])
    weather = data.get("weather_mask") or {}
    outcomes = weather.get("outcomes") or {}
    blocked = {tid[a["task_id"]] for a in outcomes.get("failed_scheduled_observations", [])}
    if not blocked <= seen:
        raise ValueError(f"Cloud outcomes do not match assignments: {path}")
    metrics = dict(data.get("metrics") or {})
    if not weather or outcomes:
        tp = sum(model["tasks"][i]["priority"] for i in seen-blocked)
        tcr = len(seen-blocked)/len(tid)
        for k,v in (("TP", tp), ("TCR", tcr)):
            if metrics.get(k) is None:
                metrics[k] = v
            elif not math.isclose(v, metrics[k], abs_tol=1e-6):
                raise ValueError(f"{k} does not match tasks in {path}")
    solver, obj = run_label(path, model["name"])
    metadata = data.get("solver_metadata") or {}
    return dict(file=path.name, solver=solver, objective=obj, a=assignments,
                m={k:metrics.get(k) for k in ("TP","TCR","BD","TM","RT")},
                gap=metadata.get("mip_gap"),
                seed=metadata.get("seed"), version=metadata.get("version"),
                blocked=sorted(blocked), weather=weather.get("config"), attitudes=attitudes)


def czml_packets(path):
    """Read one CZML packet at a time, including minified arrays."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as f:
        buf = ""
        first = True
        while True:
            block = f.read(4 * 1024 * 1024)
            buf = (buf + block).lstrip()
            if first:
                if not buf.startswith("["):
                    raise ValueError("CZML must be a packet array")
                buf = buf[1:]
                first = False
            while True:
                buf = buf.lstrip(" ,\r\n\t")
                if buf.startswith("]"):
                    return
                if not buf:
                    break
                try:
                    packet, pos = decoder.raw_decode(buf)
                except json.JSONDecodeError:
                    break
                yield packet
                buf = buf[pos:]
            if not block:
                raise ValueError(f"Incomplete CZML: {path}")


def exposure_times(model):
    times = [set() for _ in model.get("sats",())]
    for run in model.get("runs",()):
        for _,j,b,e,_ in run["a"]:
            times[j].update((b,max(b,e-1)))
            if len(model["sats"])<=20 and model["duration"]<=43200:
                times[j].update(range(math.ceil(b),math.ceil(e)))
    return times


def tracks_from_czml(path, model, sid, step):
    start = utc(model["start"])
    tracks = {}
    times = exposure_times(model)
    for packet in czml_packets(path):
        name = packet.get("id")
        if name not in sid:
            continue
        pos = packet["position"]
        pts = pos["cartographicDegrees"]
        shift = (utc(pos["epoch"]) - start).total_seconds()
        if len(pts) < 8 or len(pts)%4 or pts[0]+shift>0 or pts[-4]+shift<model["duration"]-1:
            raise ValueError(f"CZML coverage mismatch for {name}")
        line = []
        keep = times[sid[name]] if times else set()
        for i in range(0,len(pts),4):
            t = pts[i]+shift
            if i and pts[i]<=pts[i-4]:
                raise ValueError(f"Unordered CZML positions for {name}")
            if not line or t >= line[-4]+step or t in keep or i==len(pts)-4:
                line.extend([t, round(pts[i+1],6), round(pts[i+2],6), round(pts[i+3]/1000,4)])
        tracks[name] = line
    if tracks.keys() != sid.keys():
        raise ValueError(f"Missing CZML tracks for {set(sid)-set(tracks)}")
    return [tracks[name] for name in sid]


def propagated_tracks(sats, model, step):
    # Use the same UTC parser, Earth model, element order and frames as visibility.
    from utils import visibility as vis
    vis.ensure_orekit()
    from org.orekit.propagation.analytical import KeplerianPropagator
    from orekit_jpype.pyhelpers import datetime_to_absolutedate
    ctx = vis._CONTEXT
    start = utc(model["start"])
    date = datetime_to_absolutedate(start)
    horizon = model["duration"]
    grid = {j*step for j in range(math.ceil(horizon/step))} | {horizon}
    lines = []
    for sat, extra in zip(sats,exposure_times(model)):
        op = sat["orbital_params"]
        orbit = vis._build_keplerian_orbit(ctx,
            op["semi_major_axis_km"]*1000, op["eccentricity"], op["inclination_deg"],
            op["right_ascension_of_ascending_node_deg"], op["argument_of_perigee_deg"],
            op["mean_anomaly_deg"],vis._parse_epoch(op["epoch"]))
        prop = KeplerianPropagator(orbit)
        line = []
        for t in sorted(grid | extra):
            instant = date.shiftedBy(float(t))
            geo = ctx.earth.transform(prop.getPosition(instant,ctx.inertial),ctx.inertial,instant)
            line.extend([t,round(math.degrees(geo.getLongitude()),6),
                         round(math.degrees(geo.getLatitude()),6),round(geo.getAltitude()/1000,4)])
        lines.append(line)
    return lines


def geodetic(lon, lat, height_km):
    """WGS84 Cartesian position and geodetic up, in kilometres."""
    lon, lat = math.radians(lon), math.radians(lat)
    e2 = 6.6943799901413165e-3
    r = 6378.137/math.sqrt(1-e2*math.sin(lat)**2)
    normal = (math.cos(lat)*math.cos(lon),math.cos(lat)*math.sin(lon),math.sin(lat))
    point = ((r+height_km)*normal[0],(r+height_km)*normal[1],(r*(1-e2)+height_km)*normal[2])
    return point,normal


def elevation(target, point):
    origin, normal = geodetic(target["lon"],target["lat"],target.get("altitude",0))
    delta = [p-o for p,o in zip(point,origin)]
    dot = sum(d*n for d,n in zip(delta,normal))/math.hypot(*delta)
    return math.degrees(math.asin(max(-1,min(1,dot))))


def audit(model, scenario, *, strict=False):
    """Check each exposure against the source windows and independent Earth-fixed samples."""
    tracks = model.get("tracks",[])
    points = [{} for _ in tracks]
    for j,(line,required) in enumerate(zip(tracks,exposure_times(model))):
        for k in range(0,len(line),4):
            if line[k] in required:
                points[j][line[k]] = geodetic(*line[k+1:k+4])[0]
    pending = {}
    for r,run in enumerate(model["runs"]):
        run.update(issues={},elevation={})
        for i,j,b,e,_ in run["a"]:
            task = model["tasks"][i]
            sat = model["sats"][j]
            samples = run.get("attitudes",{}).get(i,[])
            if any(limit is not None and abs(v)>float(limit)+1e-4
                   for angles in samples for v,limit in zip(angles,sat["limits"])):
                run["issues"][i]="attitude"
            if not any(j==s and lo<=b and e<=hi for lo,hi,s in task["access"]):
                if len(task["access"])<task["windows"]:
                    pair = (task["id"],model["sats"][j]["id"])
                    pending.setdefault(pair,[]).append((r,i,b,e))
                else:
                    run["issues"][i]="window"
            if not points:
                continue
            times = (b,max(b,e-1))
            if len(model["sats"])<=20 and model["duration"]<=43200:
                times = (*times,*range(math.ceil(b),math.ceil(e)))
            if any(t not in points[j] for t in times):
                run["issues"].setdefault(i,"sampling")
                continue
            angle = min(elevation(task,points[j][t]) for t in times)
            run["elevation"][i]=round(angle,3)
            if angle <= max(sat["minElevation"],task["minElevation"]):
                run["issues"].setdefault(i,"elevation")
    if pending:
        origin = utc(model["start"])
        for row in load_instance(scenario)["observation_windows"]:
            pair = row["mission_id"],row["satellite_id"]
            if pair not in pending:
                continue
            for win in row["time_windows"]:
                x=(utc(win["start_time"])-origin).total_seconds()
                y=(utc(win["end_time"])-origin).total_seconds()
                pending[pair]=[a for a in pending[pair] if not (x<=a[2] and a[3]<=y)]
        for items in pending.values():
            for r,i,_,_ in items:
                model["runs"][r]["issues"][i]="window"
    for run in model["runs"]:
        if run["issues"]:
            message=f"{run['file']}: {len(run['issues'])}/{len(run['a'])} exposures failed window/geometry checks"
            if strict:
                raise ValueError(message)
            print("[audit]",message,flush=True)


def difficulty_data(scenario, workers):
    """Reuse the GitHub edition's characterisation code with its full one-second grid."""
    from Characterisation import analyze_combined_conflict as combined
    files = (scenario, Path(__file__), combined.CD_PATH, combined.RC_PATH, Path(combined.__file__))
    key = hashlib.sha256("".join(map(digest, files)).encode()).hexdigest()
    cache = BASE/"output"/"new_draw_cache"/key[:24]
    checkpoint = cache/"difficulty.json"
    if checkpoint.exists():
        try:
            data = load_instance(checkpoint)
            if data["key"] == key and all(math.isfinite(data["values"][k]) for k in METRICS):
                print("[resume] difficulty:", scenario.name)
                return data["values"]
        except (KeyError, TypeError, ValueError, OSError):
            pass
    cache.mkdir(parents=True, exist_ok=True)
    extra = load_instance(scenario)["metadata"].get("extra") or {}
    row, _ = combined.analyze_one_file(
        scenario_path=scenario, output_dir=scenario.parent, detail_dir=cache, workers=workers,
        agility_profile=extra.get("agility_profile") or "Standard-Agility",
        non_agile_transition_s=extra.get("non_agile_transition_s", 10.),
        downlink_duration_ratio=1., pair_chunk_size=20, observation_step_multiplier=1,
        max_candidates_per_task=None, max_parallel_total_candidates=200000,
        analysis_time_step_s=None, default_transition_when_angle_missing_s=11.66,
        transition_search_horizon_s=None, long_conflict_thresholds_s=[60., 120., 300.],
        critical_feasible_duration_s=120., low_elasticity_threshold=2.)
    if row is None:
        raise RuntimeError(f"Analysis failed: {scenario}")
    values = {k.rsplit("(", 1)[1][:-1]: float(v) for k, v in row.items() if k.endswith(")")}
    result = {k: values[k] for k in METRICS}
    write_file(checkpoint, json.dumps({"key": key, "values": result}, allow_nan=False).encode())
    return result


def report_model(scenario, schedules, schedule_dir, czml, no_orbits, strict, workers, analyse):
    demo = scenario == DEMO.resolve()
    model, sats, sid, tid = scenario_data(scenario)
    files = [Path(f).resolve() for f in schedules]
    explicit = set(files)
    if schedule_dir:
        folder = Path(schedule_dir).resolve()
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        files += sorted(folder.rglob(f"scheduler_{scenario.stem}_c*.json"))
    elif not files:
        files = sorted(scenario.parent.glob(f"scheduler_{scenario.stem}_c*.json"))
        if not files:
            files = sorted((BASE/"output"/"schedules").rglob(f"scheduler_{scenario.stem}_c*.json"))
    runs = []
    for path in dict.fromkeys(files):
        run = schedule_data(path, model, sid, tid, skip_other=path not in explicit)
        if run is not None:
            runs.append(run)
    if not runs and files:
        raise ValueError("No plans for this scenario and time interval")
    if not files and schedule_dir:
        print(f"[warning] No scheduler JSON files for {scenario.stem} in {schedule_dir}")
    if not schedules:
        runs.sort(key=lambda r:(r["solver"]!="Greedy",r["solver"],r["objective"]!="TP",r["objective"]))
    model["runs"] = runs
    model["archive"] = demo
    step = min(model["duration"],max(15,math.ceil(model["duration"]*len(sid)/800000)))
    if not no_orbits:
        if demo and not czml:
            czml = DOCS/"orbit.czml"
        if czml:
            model["tracks"] = tracks_from_czml(Path(czml),model,sid,step)
            model["trackSource"] = Path(czml).name
        else:
            model["tracks"] = propagated_tracks(sats,model,step)
            model["trackSource"] = "Orekit"
    audit(model,scenario,strict=strict)
    print(f"{len(sid)} satellites | {len(tid)} tasks | {model['windows']} windows | {len(runs)} plans", flush=True)
    try:
        model["difficulty"] = difficulty_data(scenario, workers) if analyse else None
    except Exception as exc:
        if strict:
            raise
        print(f"[warning] Difficulty unavailable for {scenario.name}: {exc}", flush=True)
        model["difficulty"] = None
    return model


def publish_data(directory, filename, value, *, catalog=False):
    """Use classic script data packets so reports can also open directly via file://."""
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    raw = raw.replace("<", r"\u003c").replace("\u2028", r"\u2028").replace("\u2029", r"\u2029")
    prefix = "globalThis.EOS_CATALOG=" if catalog else "document.currentScript.eosPacket="
    payload = (prefix + raw + ";\n").encode("utf8")
    revision = write_file(directory/"data"/filename, payload)
    return "data/" + filename + "?v=" + revision


def publish_scenario(directory, model, instance_digest):
    """Keep only scalar metadata and the ten descriptors in the cross-scenario index."""
    item = {k: model[k] for k in ("id", "name", "start", "duration", "distribution",
                                  "subsetSeed", "windows", "difficulty")}
    item.update(satCount=len(model["sats"]), taskCount=len(model["tasks"]),
                planCount=len(model["runs"]))
    filename = f'S{item["satCount"]}_M{item["taskCount"]}_{instance_digest[:16]}.js'
    item["file"] = publish_data(directory, filename, model)
    return item


def bundled_catalog():
    """Read the trusted, precomputed example catalogue as JSON, never by executing JS."""
    src = EXPLORER/"data"/"catalog.js"
    content = src.read_text(encoding="utf-8-sig").strip()
    prefix = "globalThis.EOS_CATALOG="
    if not content.startswith(prefix) or not content.endswith(";"):
        raise ValueError(f"Invalid catalogue: {src}")
    catalog = json.loads(content[len(prefix):-1])
    for url in [catalog["land"], *(row["file"] for row in catalog["scenarios"])]:
        filename, _, version = url.partition("?v=")
        if not re.fullmatch(r"data/[A-Za-z0-9_-]+\.js", filename):
            raise ValueError(f"Unexpected catalogue path: {url}")
        # A Windows Git checkout may translate the packaged JS line endings to CRLF.
        payload = (EXPLORER/filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(payload).hexdigest()[:16] != version:
            raise ValueError(f"Damaged or stale data packet: {filename}")
    return catalog


def build(scenario=None, schedules=(), schedule_dir=None, czml=None, output_dir=None,
          no_orbits=False, *, strict=False, workers=1, analyse=True):
    """Return the demo page or export one self-contained report directory for JSON inputs."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if scenario is None:
        if schedules or schedule_dir or czml or no_orbits or not analyse:
            raise ValueError("Specify --scenario for custom data or processing options")
        catalog = bundled_catalog()
        if output_dir is None:
            return EXPLORER/"index.html"
        sources = []
    else:
        paths = [scenario] if isinstance(scenario, (str, Path)) else scenario
        sources = list(dict.fromkeys(Path(p).resolve() for p in paths))
        if not sources or (len(sources)>1 and (schedules or czml)):
            raise ValueError("Use --schedule_dir for multiple scenarios; --schedule and --czml require one")
        if len({p.stem for p in sources}) != len(sources):
            raise ValueError("Use distinct scenario filenames to avoid mixing schedules")
    name = sources[0].stem if len(sources)==1 else "collection"
    directory = Path(output_dir or OUTPUT/name).resolve()
    if directory in (BASE, BASE.parent) or any(
            directory.is_relative_to(p.resolve()) for p in (DOCS, SITE, BASE/"draw")):
        raise ValueError("Choose an output directory separate from the published and archived sites")
    if (directory/"index.html").exists() and not (directory/"data"/"catalog.js").exists():
        raise ValueError("Refusing to overwrite an unrelated index.html")
    if sources:
        entries = []
        for src in sources:
            print("[report]", src.name, flush=True)
            model = report_model(src, schedules, schedule_dir, czml, no_orbits, strict, workers, analyse)
            entries.append(publish_scenario(directory, model, digest(src)))
            del model
        land = write_file(directory/"data"/"land.js", (EXPLORER/"data"/"land.js").read_bytes())
        catalog = {"land":"data/land.js?v="+land, "scenarios":entries}
    else:
        for url in [catalog["land"], *(item["file"] for item in catalog["scenarios"])]:
            filename = url.split("?")[0]
            write_file(directory/filename, (EXPLORER/filename).read_bytes())
    for filename in ASSETS:
        write_file(directory/filename, (EXPLORER/filename).read_bytes())
    catalog_url = publish_data(directory, "catalog.js", catalog, catalog=True)
    html = (EXPLORER/"index.html").read_text(encoding="utf8")
    html = html.replace('src="data/catalog.js"', f'src="{catalog_url}"')
    html = html.replace('href="../index.html" aria-label="EOS-Bench home"',
                        'href="https://github.com/Ethan19YQ/EOS-Bench" aria-label="EOS-Bench on GitHub"')
    target = directory/"index.html"
    write_file(target, html.encode("utf8"))
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, nargs="+", help="One or more EOS-Bench scenario JSON files")
    parser.add_argument("--schedule", type=Path, nargs="+", action="extend", default=[],
                        help="Explicit scheduler JSON files for a single instance")
    parser.add_argument("--schedule_dir", type=Path, help="Search for scheduler_<scenario>_c*.json")
    parser.add_argument("--output_dir", type=Path, help="Separate report directory, including index.html")
    parser.add_argument("--workers", type=int, default=1, help="Workers for difficulty analysis")
    parser.add_argument("--no-difficulty", action="store_true", help="Skip analysis for custom scenarios")
    parser.add_argument("--strict", action="store_true", help="Fail on audit or characterisation errors")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--czml", type=Path, help="Use existing orbit samples rather than running Orekit")
    mode.add_argument("--no-orbits", action="store_true", help="Keep the target map without orbit tracks")
    parser.add_argument("--generate_only", "--generate-only", action="store_true", help="Do not open a browser")
    parser.add_argument("--port", type=int, help="Optional local preview server port")
    args = parser.parse_args(argv)
    try:
        target = build(args.scenario, args.schedule, args.schedule_dir, args.czml, args.output_dir,
                       args.no_orbits, workers=args.workers, strict=args.strict, analyse=not args.no_difficulty)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(target, flush=True)
    if args.generate_only:
        return
    if args.port is None:
        webbrowser.open(target.as_uri())
        return
    root = SITE if target.parent == EXPLORER else target.parent
    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    with ThreadingHTTPServer(("127.0.0.1",args.port), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/{target.relative_to(root).as_posix()}"
        print(url, flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
