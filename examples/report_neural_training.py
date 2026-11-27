"""Publish immutable five-minute Lift training reports from matched SAC round logs."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


WIDTH = 300
LEVELS = ("nominal", "moderate", "full")
LEVEL_NAMES = ("基础（含执行噪声）", "中等扰动（0.55）", "完整扰动（1）")
MAX_COARSE = 320
MAX_RECENT = 120
COUNT_FIELDS = ("successes", "total", "completed_sample_steps")
EXTRA_FIELDS = ("sampled_environment_steps","optimizer_updates","partial_episodes","rounds")


def counts():
    return dict.fromkeys(COUNT_FIELDS, 0)


def totals():
    return {**counts(), **dict.fromkeys(EXTRA_FIELDS, 0), "by_strength":{k:counts() for k in LEVELS}}


def accumulate(target, addition):
    for key in (*COUNT_FIELDS, *EXTRA_FIELDS):
        target[key] += addition[key]
    for name in LEVELS:
        for key in COUNT_FIELDS:
            target["by_strength"][name][key] += addition["by_strength"][name][key]


def rate(values):
    return values["successes"] / values["total"] if values["total"] else None


def summary(values):
    result = deepcopy(values)
    result["success_rate"] = rate(values)
    for level in result["by_strength"].values():
        level["success_rate"] = rate(level)
    return result


def interval(stage, start, end, values):
    return dict(stage=stage, start_seconds=start, end_seconds=end, duration_seconds=end-start, **summary(values))


def compare(current, previous):
    def diff(a,b):
        return None if a is None or b is None else 100*(a-b)
    return dict(success_rate_change_pp=diff(rate(current),rate(previous)),
        sampled_steps_change=current["sampled_environment_steps"]-previous["sampled_environment_steps"],
        optimizer_updates_change=current["optimizer_updates"]-previous["optimizer_updates"],
        by_strength_pp={k:diff(rate(current["by_strength"][k]),rate(previous["by_strength"][k])) for k in LEVELS})


def line(stream):
    pos=stream.tell()
    raw=stream.readline()
    if not raw.endswith(b"\n"):
        stream.seek(pos)
        return None
    return json.loads(raw)


def logs(directory):
    return directory/"metrics.jsonl",directory/"episodes.jsonl"


def signature(directory):
    metric,episode=logs(directory)
    with metric.open("rb") as stream:
        first=stream.readline()
    config=directory/"config.json"
    return dict(directory=str(directory), metric_header=sha256(first).hexdigest(),
                config_sha256=sha256(config.read_bytes()).hexdigest() if config.exists() else None)


def tracking():
    return dict(metric_offset=0, episode_offset=0, last_metric=None, total=totals(),
                rolling={k:[] for k in ("all",*LEVELS)},
                plot=dict(index=0,stride=1,coarse=[],recent=[]))


def read_rounds(directory, track, *, live):
    metric_path,episode_path=logs(directory)
    if metric_path.stat().st_size < track["metric_offset"] or episode_path.stat().st_size < track["episode_offset"]:
        raise ValueError(f"{directory}: training log truncated after reporting")
    with metric_path.open("rb") as metrics, episode_path.open("rb") as events:
        metrics.seek(track["metric_offset"])
        events.seek(track["episode_offset"])
        while (m := line(metrics)) is not None:
            current={k:m[k] for k in ("round","elapsed","environment_steps","optimizer_updates","episodes","successes")}
            last=track["last_metric"]
            if last is None:
                # A resumed trainer can start at a nonzero counter baseline.
                track.update(last_metric=current,metric_offset=metrics.tell())
                continue
            if current["round"] != last["round"]+1 or any(current[k] < last[k] for k in current):
                raise ValueError(f"{directory}: unexpected counter or clock reset at round {m['round']}")
            stats=totals()
            stats["rounds"]=1
            stats["sampled_environment_steps"]=m["environment_steps"]-last["environment_steps"]
            stats["optimizer_updates"]=m["optimizer_updates"]-last["optimizer_updates"]
            results=[]
            sampled=0
            future=False
            while True:
                pos=events.tell()
                row=line(events)
                if row is None:
                    break
                if row["round"]>m["round"]:
                    events.seek(pos)
                    future=True
                    break
                if row["round"]!=m["round"]:
                    raise ValueError(f"{directory}: out-of-order episode at round {m['round']}")
                sampled+=row["steps"]
                if row["partial"]:
                    stats["partial_episodes"]+=1
                    continue
                if type(row["success"]) is not bool:
                    raise ValueError(f"{directory}: invalid terminal success flag")
                level=LEVELS[row["seed"]%3]
                won=int(row["success"])
                for block in (stats,stats["by_strength"][level]):
                    block["successes"]+=won
                    block["total"]+=1
                    block["completed_sample_steps"]+=row["steps"]
                results.append((level,won))
            actual=(stats["total"], stats["successes"], sampled)
            expected=(m["episodes"]-last["episodes"], m["successes"]-last["successes"], stats["sampled_environment_steps"])
            if actual!=expected:
                if live and not future and all(a<=b for a,b in zip(actual,expected)) and actual!=expected:
                    # A mirrored/live event log can lag its metrics. Retry from this round on the next invocation.
                    break
                raise ValueError(f"{directory}: round {m['round']} mismatched episodes/metrics: {actual} versus {expected}")
            track.update(last_metric=current,metric_offset=metrics.tell(),episode_offset=events.tell())
            yield current["elapsed"],stats,results


def record(track, elapsed, stats, results):
    accumulate(track["total"],stats)
    if not results:
        return
    recent=track["rolling"]
    for level,won in results:
        for key in ("all",level):
            buf=recent[key]
            buf.append(won)
            if len(buf)>50:
                del buf[0]
    plot=track["plot"]
    plot["index"]+=1
    i=plot["index"]
    def rolling(k):
        return sum(recent[k])/50 if len(recent[k])==50 else None
    pt=[i,elapsed/60,rolling("all"),rate(track["total"]),*(rolling(k) for k in LEVELS)]
    plot["recent"].append(pt)
    if len(plot["recent"])>MAX_RECENT:
        del plot["recent"][0]
    if i==1 or i%plot["stride"]==0:
        plot["coarse"].append(pt)
    if len(plot["coarse"])>MAX_COARSE:
        plot["stride"]*=2
        plot["coarse"]=[p for p in plot["coarse"] if p[0]==1 or p[0]%plot["stride"]==0]


def curve(track):
    pts={p[0]:p[1:] for p in (*track["plot"]["coarse"],*track["plot"]["recent"])}
    return [pts[n] for n in sorted(pts)]


def recent_summary(track):
    return {k:dict(successes=sum(v),total=len(v),success_rate=sum(v)/len(v) if v else None)
            for k,v in track["rolling"].items()}


def previous_segment(directory):
    with (directory/"metrics.jsonl").open("rb") as metrics:
        last=None
        while (row:=line(metrics)) is not None:
            last=row
    if last is None:
        raise ValueError(f"{directory}: previous training segment has no round metrics")
    end=float(last["elapsed"])
    start=max(0.,end-WIDTH)
    tail=totals()
    track=tracking()
    for elapsed,stats,results in read_rounds(directory,track,live=False):
        record(track,elapsed,stats,results)
        if elapsed>start:
            accumulate(tail,stats)
    return dict(duration_seconds=end, total=track["total"], tail=interval("previous",start,end,tail),
                points=curve(track), last50=recent_summary(track))


def receipt(state, end):
    track, prior=state["current"],state["previous"]
    window=interval("continuation",end-WIDTH,end,state["active_bucket"])
    previous=state["previous_window"] or prior["tail"]
    together=deepcopy(prior["total"])
    accumulate(together,track["total"])
    return dict(continuation_minutes=end//60, cumulative_training_minutes=(prior["duration_seconds"]+end)/60,
        time_assignment="All episodes and gradients use completion elapsed of their matching round, (start, end].",
        episode_rule="Training-policy completed episodes only. Per-strength steps exclude partial episodes. Total sampled environment steps include partial work. Gradients mix replay across strengths.",
        previous_window_is_shorter=previous["duration_seconds"]<WIDTH,
        window=window, previous_window=previous, change_vs_previous_window=compare(window,previous),
        previous_stage_duration_seconds=prior["duration_seconds"], previous_stage=summary(prior["total"]),
        previous_stage_last_window=prior["tail"], change_vs_previous_stage_last_window=compare(window,prior["tail"]),
        change_vs_previous_stage_total=compare(window,prior["total"]),
        continuation_total=summary(track["total"]), both_stages_total=summary(together),
        continuation_last50=recent_summary(track), previous_stage_last50=prior["last50"],
        curve_columns=["segment_minute","last50_rate","segment_cumulative_rate","nominal_last50","moderate_last50","full_last50"],
        curves={"previous":prior["points"],"continuation":curve(track)})


def font_file(specified):
    if specified:
        if not specified.is_file():
            raise FileNotFoundError(specified)
        return specified
    candidates=(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "C:/Windows/Fonts/msyh.ttc","/System/Library/Fonts/PingFang.ttc")
    for path in map(Path,candidates):
        if path.is_file():
            return path
    for pattern in ("**/NotoSansSC*.ttf","**/NotoSansSC*.otf","**/SourceHanSansSC*.*"):
        match=next(Path("/usr/share/fonts").glob(pattern),None)
        if match:
            return match
    raise ValueError("找不到可显示中文的字体，请用 --font 指定 Noto Sans SC 字体文件")


def chart(report, font, output):
    # Pillow is already present in the simulation environment. No display or plotting backend is needed.
    from PIL import Image, ImageDraw, ImageFont
    family=str(font_file(font))
    fonts={n:ImageFont.truetype(family,n) for n in (18,20,23,26,34)}
    for size, face in fonts.items():
        try:
            instances = face.get_variation_names()
        except OSError:
            continue
        weight = b"SemiBold" if size >= 26 and b"SemiBold" in instances else b"Regular"
        if weight in instances:
            face.set_variation_by_name(weight)
    image=Image.new("RGB",(1600,790),"white")
    draw=ImageDraw.Draw(image)
    ink="#233141"
    muted="#465968"
    grid="#D7E0E4"
    mark="#737C81"
    stage_end=report["previous_stage_duration_seconds"]/60
    end=report["cumulative_training_minutes"]
    def label(x,y,s,size=20,color=ink,anchor="lt"):
        draw.text((x,y),s,font=fonts[size],fill=color,anchor=anchor)
    def axis_ticks(maximum):
        proposed=maximum/6
        unit=10**math.floor(math.log10(proposed))
        step=next(m*unit for m in (1,2,5,10) if m*unit>=proposed)
        return [i*step for i in range(int(maximum/step)+1)]
    def stroke(points,color,style):
        if len(points)<2:
            return
        if style=="solid":
            draw.line(points,fill=color,width=3)
            return
        pattern=(13.,7.) if style=="dash" else (13.,5.,3.,5.)
        slot=0
        remaining=pattern[slot]
        for (x0,y0),(x1,y1) in zip(points,points[1:]):
            dx,dy=x1-x0,y1-y0
            length=math.hypot(dx,dy)
            at=0.
            while at<length:
                piece=min(remaining,length-at)
                end_at=at+piece
                if slot%2==0:
                    draw.line((x0+dx*at/length,y0+dy*at/length,
                               x0+dx*end_at/length,y0+dy*end_at/length),fill=color,width=3)
                remaining-=piece
                if remaining<1e-8:
                    slot=(slot+1)%len(pattern)
                    remaining=pattern[slot]
                at=end_at
    def panel(x1,x2,title,series):
        y1,y2=172,506
        label(x1,86,title,26)
        lx=x1
        for idx,name,color,style in series:
            stroke([(lx,135),(lx+42,135)],color,style)
            label(lx+49,124,name,18)
            lx+=int(draw.textlength(name,font=fonts[18]))+68
        def xcoord(t):
            return x1+(x2-x1)*t/end
        def ycoord(p):
            return y2-(y2-y1)*p
        for i in range(6):
            y=ycoord(i/5)
            draw.line((x1,y,x2,y),fill=grid,width=1)
            label(x1-9,y,f"{20*i}%",18,muted,"rm")
        for n in axis_ticks(end):
            x=xcoord(n)
            draw.line((x,y2,x,y2+7),fill=mark,width=1)
            label(x,y2+10,f"{n:g}",18,muted,"mt")
        draw.line((x1,y1,x1,y2,x2,y2),fill=mark,width=2)
        boundary=xcoord(stage_end)
        for y in range(y1,y2,11):
            draw.line((boundary,y,boundary,min(y2,y+6)),fill=mark,width=2)
        label(min(max(x1+5,boundary+6),x2-92),y1+4,"重建 Q",18,muted)
        for column,name,color,style in series:
            for phase,shift in (("previous",0.),("continuation",stage_end)):
                points=[(xcoord(row[0]+shift),ycoord(row[column]))
                        for row in report["curves"][phase] if row[column] is not None]
                stroke(points,color,style)
                if points:
                    px,py=points[-1]
                    draw.ellipse((px-2,py-2,px+2,py+2),fill=color)
        label((x1+x2)/2,y2+44,"累计训练时间（分钟）",20,muted,"mt")
    def fmt(w):
        percent=f"{100*w['success_rate']:.1f}%" if w["success_rate"] is not None else "无完整回合"
        return (f"{w['successes']}/{w['total']} 成功（{percent}）    采样 {w['sampled_environment_steps']:,} 步"
                f"    梯度更新 {w['optimizer_updates']:,} 次")
    label(66,24,f"Lift 强化学习训练曲线，续训第 {report['continuation_minutes']} 分钟",34)
    panel(96,762,"全部工况的成功率",[(1,"最近 50 回合","#277658","solid"),(2,"本段累计","#6B7280","dash")])
    panel(889,1554,"各扰动强度最近 50 回合的成功率",[
        (3,LEVEL_NAMES[0],"#2767AA","solid"),(4,LEVEL_NAMES[1],"#16877F","dash"),(5,LEVEL_NAMES[2],"#C56816","dashdot")])
    current=report["window"]
    previous=report["previous_window"]
    label(72,605,f"本窗　续训 {current['start_seconds']/60:g}–{current['end_seconds']/60:g} 分钟　　{fmt(current)}",23)
    origin="上一训练段末" if previous["stage"]=="previous" else "续训前窗"
    duration=previous["duration_seconds"]/60
    suffix="，不足 5 分钟" if previous["duration_seconds"]<WIDTH else ""
    label(72,653,f"前窗　{origin} {duration:.2f} 分钟{suffix}　　{fmt(previous)}",23)
    label(72,721,"随机训练策略的完整回合。各档均含 0.003 弧度执行器噪声；每条最近曲线从本段或该档满 50 回合起绘。",18,muted)
    image.save(output,format="PNG")
    image.close()


def write_atomic(path, writer, *, replace):
    with NamedTemporaryFile(dir=path.parent, suffix=".part",delete=False) as stream:
        pending=Path(stream.name)
    try:
        writer(pending)
        if replace:
            pending.replace(path)
        else:
            try:
                os.link(pending,path)
            except FileExistsError:
                pass
    finally:
        pending.unlink(missing_ok=True)


def write_json(path,data,*,replace=False):
    def writer(p):
        with p.open("w",encoding="utf-8") as stream:
            json.dump(data,stream,ensure_ascii=False,allow_nan=False,separators=(",",":"))
            stream.write("\n")
    write_atomic(path,writer,replace=replace)


@contextmanager
def report_lock(path):
    with path.open("a+b") as lock:
        if os.name=="nt":
            import msvcrt
            if not lock.tell():
                lock.write(b"x")
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                yield False
                return
        else:
            import fcntl
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
        yield True


def publish(state, reports, font):
    end=state["next_end"]
    data=receipt(state,end)
    minute=end//60
    json_path=reports/f"{minute:04d}min.json"
    picture=reports/f"{minute:04d}min.png"
    if not picture.exists():
        frozen=json.loads(json_path.read_bytes()) if json_path.exists() else data
        write_atomic(picture,lambda p:chart(frozen,font,p),replace=False)
    if not json_path.exists():
        write_json(json_path,data)
    state["previous_window"]=data["window"]
    state["active_bucket"]=totals()
    state["next_end"]+=WIDTH
    print(json.dumps(dict(minutes=minute, png=str(picture), json=str(json_path), window=data["window"],
                          change_pp=data["change_vs_previous_window"]["success_rate_change_pp"]),ensure_ascii=False),flush=True)


def report(previous,current,font):
    cur_metrics,cur_episodes=logs(current)
    if not cur_metrics.exists() or not cur_episodes.exists():
        print("等待续训的 metrics.jsonl 和 episodes.jsonl")
        return
    with cur_metrics.open("rb") as stream:
        if line(stream) is None:
            print("等待第一条完整的训练指标")
            return
    reports=current/"reports"
    reports.mkdir(parents=True,exist_ok=True)
    with report_lock(reports/".report.lock") as acquired:
        if not acquired:
            print("已有报告进程正在读取本次训练")
            return
        key=dict(previous=signature(previous),current=signature(current),
                 previous_sizes=[p.stat().st_size for p in logs(previous)])
        cache=reports/".report_state_v1.json"
        if cache.exists():
            state=json.loads(cache.read_bytes())
            if state["source"]!=key:
                raise ValueError("Training sources changed under an existing reports directory")
        else:
            state=dict(source=key, previous=previous_segment(previous), current=tracking(),
                       next_end=WIDTH,active_bucket=totals(),previous_window=None)
        before=state["current"]["metric_offset"]
        for elapsed,stats,results in read_rounds(current,state["current"],live=True):
            # A step/episode/update belongs to the round's logged completion time.
            while elapsed>state["next_end"]:
                publish(state,reports,font)
            record(state["current"],elapsed,stats,results)
            accumulate(state["active_bucket"],stats)
            if elapsed==state["next_end"]:
                publish(state,reports,font)
        if before!=state["current"]["metric_offset"] or not cache.exists():
            write_json(cache,state,replace=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous",type=Path,default=Path("outputs/lift-staged-20261127-a/online/seed-419"))
    parser.add_argument("--current",type=Path,default=Path("outputs/lift-continuous-20261127-a"))
    parser.add_argument("--font",type=Path,help="Chinese TrueType/OpenType font, e.g. Noto Sans SC")
    args=parser.parse_args()
    report(args.previous.resolve(),args.current.resolve(),args.font)
