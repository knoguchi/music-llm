"""PDMXの一覧から、曲ごとのタグ(作曲者・時代・曲種・編成・星・長短調・長さ)を作る。書いてある情報を拾うだけ。"""
import collections, csv, re, sys
import numpy as np
from music_llm.data.corpus import ROOT, NOTE0

ERAS = {
 "ルネサンス": "palestrina|byrd|dowland|lasso|lassus|marenzio|susato|victoria|tallis|josquin|pallavicino|massaino|monteverdi|gibbons|morley|praetorius|gesualdo|d'india|kapsperger",
 "バロック": "bach|handel|händel|vivaldi|purcell|scarlatti|telemann|corelli|pachelbel|rameau|couperin|valls|albinoni|buxtehude|lully|pergolesi|marcello|tartini",
 "古典派": "mozart|haydn|beethoven|clementi|czerny|diabelli|kuhlau|gluck|boccherini|sor|giuliani|carulli",
 "ロマン派": "chopin|schubert|schumann|brahms|liszt|mendelssohn|tchaikovsky|tschaikowsky|grieg|dvor[aá]k|dvořák|verdi|wagner|bruckner|mahler|saint-sa[eë]ns|faur[eé]|franck|bizet|paganini|strauss|offenbach|rossini|puccini|burgm[uü]ller|tarrega|tárrega|albeniz|albéniz|granados|mussorgsky|rimsky|borodin|gounod|elgar|rachmanino|sousa|foster",
 "近代": "debussy|ravel|satie|bart[oó]k|stravinsky|prokofiev|shostakovich|scriabin|poulenc|holst|vaughan williams|gershwin|joplin|sibelius|kod[aá]ly|messiaen|britten|barber|villa-lobos",
 "現代": "piazz?oll?a|morricone|kondo|toby fox|hisaishi|uematsu|john williams|hans zimmer|einaudi|yiruma|zelda|mario|undertale|pokemon|pokémon|final fantasy|beatles|disney|anime|soule|mancini|nyman",
}
FORMS = {
 "フーガ": r"fug(?:a|ue|hetta|en)\b|\bfuge\b", "カノン": r"\bcanons?\b|\bkanon\b", "コラール": r"\bchorale?s?\b|\bchoral\b", "インヴェンション": r"\binventi?ons?\b|\bsinfonia\b",
 "ソナタ": r"\bsonat[ae]s?\b|\bsonatin[ae]?\b", "協奏曲": r"\bconcert(?:o|i|os)\b|\bkonzert\b", "交響曲": r"\bsymphon(?:y|ie|ies)\b|\bsinfonie\b", "前奏曲": r"\bpr[eéä]lud(?:e|es|io|ium)\b", "練習曲": r"\b[eé]tudes?\b|\bstud(?:y|ies)\b|\bexercises?\b",
 "夜想曲": r"\bnocturnes?\b", "バラード": r"\bballades?\b", "スケルツォ": r"\bscherzo\b", "即興曲": r"\bimpromptus?\b", "ラプソディ": r"\brhapsod", "変奏曲": r"\bvariations?\b|\bvariationen\b",
 "ワルツ": r"\bwaltz(?:es)?\b|\bvalses?\b|\bwalzer\b", "マズルカ": r"\bmazurkas?\b", "ポロネーズ": r"\bpolonaises?\b", "メヌエット": r"\bminuets?\b|\bmenuets?\b|\bmenuetto\b", "ガヴォット": r"\bgavott?es?\b", "ブーレ": r"\bbourr?[eé]es?\b",
 "サラバンド": r"\bsaraband[ae]?\b", "クーラント": r"\bcourantes?\b|\bcorrente\b", "アルマンド": r"\balleman?d[ae]?s?\b|\balmain\b", "ジーグ": r"\bgigues?\b|\bjigs?\b", "リール": r"\breels?\b|\bstrathspey\b|\bhornpipe\b", "ポルカ": r"\bpolkas?\b",
 "行進曲": r"\bmarch(?:e|es)?\b|\bmarsch\b", "ラグ": r"\brag(?:time)?s?\b", "タンゴ": r"\btangos?\b|libertango", "ミサ・宗教曲": r"\bmass\b|\bmissa\b|\bkyrie\b|\bave maria\b|\bmotet|\bsanctus\b|\bagnus\b|\bmagnificat\b|\brequiem\b",
 "賛美歌": r"\bhymns?\b|\blord\b|\bjesus\b|\bgod\b|\bsavio[u]?r\b|\bchrist\b|\bholy\b|\bheaven", "マドリガル": r"\bmadrigal", "歌曲": r"\bsongs?\b|\blied(?:er)?\b|\baria\b|\bchanson\b|\bcanzon", "子守歌": r"\blullab|\bberceuse\b|\bwiegenlied\b", "組曲": r"\bsuites?\b|\bpartitas?\b",
}
FIELDS = ["作曲者", "時代", "曲種", "分野", "編成", "星", "長短調", "長さ"]
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]); MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
ALIAS = {"händel": "handel", "tschaikowsky": "tchaikovsky", "lassus": "lasso", "tarrega": "tárrega", "albeniz": "albéniz", "faure": "fauré", "saint-saens": "saint-saëns", "dvorak": "dvořák", "dvorák": "dvořák", "bartok": "bartók", "pokemon": "pokémon", "burgmuller": "burgmüller", "piazzola": "piazzolla", "piazola": "piazzolla", "piazolla": "piazzolla"}


def players(tracks, n):
    p = [int(x) for x in tracks.split("-") if x.lstrip("-").isdigit()]
    f = [min(max(x, 0) // 8, 15) for x in p] or [0]
    k = {0: "鍵盤", 1: "鍵盤", 2: "オルガン", 3: "ギター", 4: "ギター", 5: "弦楽", 6: "声・合奏", 7: "金管", 8: "木管", 9: "木管"}
    s = {k.get(x, "その他") for x in f}
    if s == {"鍵盤"}: return "鍵盤独奏" if len(f) <= 2 else "鍵盤合奏"
    if len(s) == 1: return s.pop() + ("独奏" if len(f) == 1 else "合奏")
    return "鍵盤つき合奏" if "鍵盤" in s else "混合合奏"


def tags(x, ids):
    who = " ".join((x["composer_name"], x["artist_name"], x["title"], x["subtitle"])).lower(); title = (x["title"] + " " + x["subtitle"]).lower()
    r = dict.fromkeys(FIELDS)
    if re.search(r"c\.? ?p\.? ?e\.? bach|carl philipp|j\.? ?c\.? bach|johann christian", who): r["時代"] = "古典派"
    else:
        for e, pat in ERAS.items():
            m = re.search(r"\b(?:" + pat + r")", who.replace("offenbach", "offenbach").replace("bacharach", ""))
            if m: r["時代"] = e; c = m.group(0); r["作曲者"] = ALIAS.get(c, c); break
    for f, pat in FORMS.items():
        if re.search(pat, title): r["曲種"] = f; break
    g = x["genres"]; r["分野"] = None if g == "NA" else g.split("-")[0]
    r["編成"] = players(x["tracks"], x["n_tracks"]); s = float(x["rating"] or 0); r["星"] = None if s == 0 else "4以上" if s >= 4 else "4未満"
    n = ids[(ids >= NOTE0) & (ids % 2 == 1)]; h = np.bincount(((n.astype(int) - NOTE0) // 2 + 21) % 12, minlength=12)
    a = [np.corrcoef(np.roll(MAJ, k), h)[0, 1] for k in range(12)]; b = [np.corrcoef(np.roll(MIN, k), h)[0, 1] for k in range(12)]
    if abs(max(a) - max(b)) > .03: r["長短調"] = "長調" if max(a) > max(b) else "短調"
    k = int((ids == 3).sum()); r["長さ"] = next(v for t, v in ((16, "〜16小節"), (32, "〜32小節"), (64, "〜64小節"), (128, "〜128小節"), (10**9, "129小節〜")) if k <= t)
    return r


if __name__ == "__main__":
    z = np.load(ROOT + "/data/pdmx/all.npz"); off = np.r_[0, np.cumsum(z["size"])]; ids = z["ids"]; at = {k: i for i, k in enumerate(z["key"].tolist())}
    csv.field_size_limit(10**9); T = [None] * len(at)
    for x in csv.DictReader(open(ROOT + "/data/pdmx/PDMX.csv", encoding="utf-8")):
        i = at.get(x["mid"].split("/")[-1].split(".")[0])
        if i is not None: T[i] = tags(x, ids[off[i]:off[i + 1]])
    assert None not in T
    C = {f: collections.Counter(t[f] for t in T if t[f]) for f in FIELDS}
    names = [f + ":不明" for f in FIELDS] + [f"{f}:{v}" for f in FIELDS for v, n in C[f].most_common() if n >= 15]
    ix = {n: i for i, n in enumerate(names)}
    tab = np.array([[ix.get(f"{f}:{t[f]}", ix[f + ":不明"]) for f in FIELDS] for t in T], np.int16)
    np.savez(ROOT + "/data/pdmx/tags.npz", names=np.array(names), tags=tab)
    print("タグ", len(names)); [print(f, f"分かる曲 {100 * np.mean(tab[:, j] >= len(FIELDS)):.0f}%", C[f].most_common(42)) for j, f in enumerate(FIELDS)]
