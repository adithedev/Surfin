"""Surfin ML engine: explainable emotion model + personal-baseline drift detection + risk gate.
Pure Python (stdlib only) -> tiny, fast cold starts, runs on free serverless."""
import math, re, statistics as st

EMOS = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]
VAL = {"joy": 1.0, "surprise": 0.2, "neutral": 0.0, "sadness": -0.8, "fear": -0.7, "anger": -0.8, "disgust": -0.7}
_L = {
 "joy": "happy:2 glad:1.8 great:1.6 good:1 awesome:2 love:1.8 excited:2 hopeful:1.6 hope:1.2 proud:1.8 grateful:1.8 calm:1.4 relaxed:1.5 peaceful:1.6 better:1 fun:1.4 smile:1.4 enjoy:1.6 relieved:1.6 okay:.5 fine:.4 wonderful:2 laugh:1.5 win:1.3 khush:2 accha:1",
 "sadness": "sad:2 depressed:2.4 lonely:2.2 alone:1.5 empty:2 numb:1.8 hopeless:2.4 cry:1.8 crying:1.9 tears:1.6 miss:1.2 lost:1.4 hurt:1.4 down:1.2 blue:1.4 tired:1.1 exhausted:1.5 worthless:2.4 heavy:1.4 grief:2 broken:2 disconnected:1.8 isolated:1.9 unhappy:2 udaas:2 dukhi:2 akela:2 thak:1.2",
 "fear": "anxious:2.2 anxiety:2.2 scared:2 afraid:2 worried:1.8 worry:1.6 panic:2.4 panicked:2.4 nervous:1.8 stressed:1.9 stress:1.7 overwhelmed:2.1 dread:2 terrified:2.4 tense:1.6 restless:1.5 uneasy:1.6 pressure:1.4 ghabrahat:2 tension:1.7 darr:2",
 "anger": "angry:2.2 mad:1.8 furious:2.5 annoyed:1.5 irritated:1.6 frustrated:1.9 hate:2.2 rage:2.4 resent:1.8 unfair:1.5 pissed:2 gussa:2",
 "disgust": "disgusted:2.2 gross:1.6 sick:1.2 nauseous:1.6 awful:1.5 horrible:1.6 ashamed:1.8 guilty:1.7 shame:1.7 pathetic:1.6",
 "surprise": "surprised:2 shocked:2.2 suddenly:1.2 unexpected:1.8 wow:1.8 stunned:2 unbelievable:1.6",
}
LEX = {w.split(":")[0]: (e, float(w.split(":")[1])) for e, s in _L.items() for w in s.split()}
NEG = set("not no never cant can't dont don't isnt isn't wasnt wasn't wont won't cannot nahi nahin without hardly".split())
BOOST = set("very so really extremely totally completely deeply super too constantly always".split())
DAMP = set("slightly bit little somewhat kinda mildly barely".split())
EMOJI = {"😢": ("sadness", 1.8), "😭": ("sadness", 2), "😞": ("sadness", 1.5), "😰": ("fear", 2), "😱": ("fear", 2.2), "😡": ("anger", 2), "😠": ("anger", 1.8),
         "😊": ("joy", 1.6), "😄": ("joy", 1.8), "🙂": ("joy", 1), "🥰": ("joy", 2), "😤": ("anger", 1.5), "😶": ("sadness", 1.2), "🤢": ("disgust", 1.8)}
CRISIS = [r"kill (my|him|her)?self", r"end (my life|it all)", r"want(ed)? to die", r"suicid\w*", r"(hurt|harm)(ing)? myself", r"self[- ]?harm",
          r"better off (dead|without me)", r"marna chahta", r"jeena nahi"]
CRISIS_UNGUARDED = [r"(don'?t|do not|no longer) want to (live|be here|exist)", r"can'?t (go on|do this anymore)"]
HOPELESS = [r"no point", r"give up", r"nobody cares", r"burden", r"no way out", r"hopeless", r"worthless", r"can'?t take (it|this)"]
RESOURCES = [{"name": "Tele-MANAS (Govt. of India, 24x7)", "contact": "14416"},
             {"name": "iCall (TISS)", "contact": "9152987821"},
             {"name": "Emergency services", "contact": "112"}]

def _tok(text): return re.findall(r"[\w']+|[^\w\s]", text.lower())

def analyze_emotion(text, mood=None, intensity=None):
    toks, s, why = _tok(text), dict.fromkeys(EMOS, 0.0), []
    but = next((i for i, t in enumerate(toks) if t in ("but", "however", "though")), -1)
    for i, t in enumerate(toks):
        hit = LEX.get(t) or EMOJI.get(t)
        if not hit: continue
        e, w = hit
        win = toks[max(0, i - 3):i]
        if any(x in NEG for x in win):                      # negation handling
            if e == "joy": e, w = "sadness", w * .7
            else: e, w = "neutral", w * .5
        if win and win[-1] in BOOST: w *= 1.5
        if win and win[-1] in DAMP: w *= .6
        if but >= 0: w *= 1.4 if i > but else .7            # clause after "but" carries the feeling
        if text.isupper() and len(text) > 8: w *= 1.2
        s[e] += w; why.append({"token": t, "emotion": e, "weight": round(w, 2)})
    if mood and mood.lower() in LEX: e, w = LEX[mood.lower()]; s[e] += w * (.5 + (intensity or 50) / 100)
    s["neutral"] += 0.8                                      # prior: no evidence -> neutral
    z = [math.exp(s[e] / 1.2) for e in EMOS]; tot = sum(z)
    p = {e: round(v / tot, 4) for e, v in zip(EMOS, z)}
    top = max(p, key=p.get)
    val = round(sum(p[e] * VAL[e] for e in EMOS), 4)
    neg = round(sum(p[e] for e in ("sadness", "fear", "anger", "disgust")), 4)
    return {"top_emotion": top, "top_score": p[top], "all_scores": p, "valence": val, "negative_ratio": neg,
            "explain": sorted(why, key=lambda x: -x["weight"])[:8]}

def _ewma(xs, a=.4):
    m = xs[0]
    for x in xs[1:]: m = a * x + (1 - a) * m
    return m

def _clip(x): return max(0.0, min(1.0, x))

def detect_drift(prior, cur):
    """prior: past valences (oldest->newest); cur: new valence. Robust personal baseline + EWMA z + CUSUM + slope."""
    n = len(prior) + 1
    if n < 5:
        return {"drift_level": "LEARNING", "drift_score": 0.0, "baseline_stable": False, "signals_triggered": [],
                "baseline_valence_mean": round(st.mean(prior), 3) if prior else None, "n_entries": n,
                "drift_message": f"Learning your baseline ({n}/5 entries). Keep journaling.", "drift_action": "Log a few more entries to unlock drift detection."}
    base = prior[:7]  # frozen onboarding baseline (first 7 entries)
    m = st.median(base); sig = max(1.4826 * st.median([abs(x - m) for x in base]), .15)
    seq = prior + [cur]; z = (_ewma(seq[-4:]) - m) / sig
    S = 0.0
    for x in seq[-10:]: S = max(0.0, S + (m - x) - .5 * sig)
    k = min(7, len(seq)); xs = range(k); ys = seq[-k:]; mx, my = st.mean(xs), st.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sum((x - mx) ** 2 for x in xs) or 1)
    streak = 0
    for x in reversed(seq):
        if x < m - .5 * sig: streak += 1
        else: break
    score = round(.45 * _clip(-z / 3) + .30 * _clip(S / (4 * sig)) + .15 * _clip(-slope * 6 / .6) + .10 * _clip(streak / 5), 3)
    sigs = []
    if z < -1.5: sigs.append(f"Mood is {abs(z):.1f}σ below your personal baseline")
    if S > 2 * sig: sigs.append("Sustained downward shift detected (CUSUM)")
    if slope < -.05: sigs.append("Valence trending down over recent entries")
    if streak >= 3: sigs.append(f"{streak} consecutive low-mood entries")
    lvl = "NORMAL" if score < .25 else "WATCH" if score < .5 else "ELEVATED" if score < .75 else "HIGH"
    msg = {"NORMAL": "Your emotional state is within your personal normal range.", "WATCH": "A small dip from your usual pattern. Worth noticing.",
           "ELEVATED": "A clear, sustained shift from your baseline.", "HIGH": "A strong, sustained drift from your baseline."}[lvl]
    act = {"NORMAL": "Keep up what's working.", "WATCH": "Try a grounding habit today and journal again tonight.",
           "ELEVATED": "Reach out to someone you trust and prioritise sleep, food and movement.",
           "HIGH": "Please consider talking to a counsellor or someone you trust soon."}[lvl]
    return {"drift_level": lvl, "drift_score": score, "baseline_stable": len(prior) >= 7, "signals_triggered": sigs,
            "baseline_valence_mean": round(m, 3), "baseline_sigma": round(sig, 3), "z_score": round(z, 2), "n_entries": n,
            "drift_message": msg, "drift_action": act}

def assess_risk(text, drift_score=0.0, neg=0.0):
    t = text.lower(); hit = False
    for pat in CRISIS:
        for m in re.finditer(pat, t):
            if not any(w in NEG for w in t[:m.start()].split()[-3:]): hit = True
    hit = hit or any(re.search(p, t) for p in CRISIS_UNGUARDED)
    hope = sum(bool(re.search(p, t)) for p in HOPELESS)
    score = 1.0 if hit else round(_clip(.3 * hope + .25 * drift_score + .2 * neg), 3)
    lvl = "CRISIS" if hit else "ELEVATED" if score >= .55 else "WATCH" if score >= .3 else "SAFE"
    msg = "You matter. Please reach out right now; you don't have to carry this alone." if lvl == "CRISIS" else ""
    return {"risk_level": lvl, "risk_score": score, "crisis_message": msg, "sos_trigger": lvl == "CRISIS",
            "resources": RESOURCES if lvl in ("CRISIS", "ELEVATED") else []}

def process_entry(text, history=(), mood=None, intensity=None):
    r = analyze_emotion(text, mood, intensity)
    d = detect_drift([float(h["valence"]) for h in history if "valence" in h], r["valence"])
    r.update(d); r.update(assess_risk(text, d["drift_score"], r["negative_ratio"]))
    return r

def insights(history):
    v = [h["valence"] for h in history if "valence" in h]
    if not v: return {"entries": 0}
    from collections import Counter
    c = Counter(h.get("top_emotion", "neutral") for h in history)
    return {"entries": len(v), "avg_valence": round(st.mean(v), 3), "volatility": round(st.pstdev(v), 3) if len(v) > 1 else 0,
            "emotion_counts": dict(c), "dominant_emotion": c.most_common(1)[0][0], "best": max(v), "worst": min(v)}

_BANK = {
 "sadness": ["That sounds really heavy. I'm glad you put it into words. What part weighs on you most right now?", "I hear you. Sadness is allowed to take up space. Is there one small thing that would feel like relief today?"],
 "fear": ["That sounds like a lot of worry at once. Let's slow it down: what is the one thing you can control in the next hour?", "Anxiety is your mind trying to protect you. Try breathing in for 4, holding 4, out for 4. What's feeding it most?"],
 "anger": ["Your frustration makes sense. What happened that crossed a line for you?", "Anger is energy. Before acting, take 90 seconds. What do you need right now?"],
 "disgust": ["That sounds really uncomfortable. What about it is sitting worst with you?"],
 "joy": ["I love hearing that! What made today feel good? Let's remember it for harder days.", "That's a real win. What helped you get here?"],
 "surprise": ["Wow, that caught you off guard. How are you feeling about it now?"],
 "neutral": ["I'm here and listening. How has your day been, really?", "Tell me more. What's on your mind?"]}

def chat_reply(message, turn=0):
    a = analyze_emotion(message); risk = assess_risk(message, 0, a["negative_ratio"])
    if risk["sos_trigger"]:
        return {"response": "I'm really glad you told me. Your life matters. Please call Tele-MANAS 14416 or iCall 9152987821 now, or 112 in an emergency. I'm here too.", "sos_trigger": True, "emotion": a["top_emotion"]}
    opts = _BANK[a["top_emotion"]]
    return {"response": opts[turn % len(opts)], "sos_trigger": False, "emotion": a["top_emotion"]}

SAMPLE = ["Great day, finished my project and went for a walk. Feeling happy!", "Calm morning, chai and music. Pretty good.", "Excited about the weekend plans with friends.",
 "Okay day. Busy but fine.", "Had a good chat with mom, feeling grateful.", "Pretty relaxed, enjoyed cooking dinner.", "Happy to catch up on sleep, feeling peaceful.",
 "Tired today and a bit stressed about deadlines.", "I'm worried about exams and can't focus. Feeling anxious.", "Didn't sleep well, feeling really down and alone.",
 "Skipped lunch again. Feeling empty and exhausted.", "Everything feels heavy. I'm so tired of pretending I'm fine.", "I feel numb and disconnected from everyone.", "Feeling hopeless today, nobody cares and there's no point."]

def sample_journey():
    import datetime as dt
    hist, out = [], []
    for i, txt in enumerate(SAMPLE):
        r = process_entry(txt, hist); r["text"] = txt
        r["timestamp"] = (dt.datetime.now() - dt.timedelta(days=len(SAMPLE) - i)).isoformat()
        hist.append(r); out.append(r)
    return out
