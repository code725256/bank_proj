
import os, re, time, sqlite3, requests, fitz, pandas as pd
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from tqdm import tqdm

BASE_URL = "https://phst.kaznu.kz/index.php/journal"
ARCHIVE_URL = BASE_URL + "/issue/archive"
CACHE_DIR = "pdf_cache"
EXCEL_FILE = "results.xlsx"
DB_FILE = "results.sqlite"
DELAY = 0.35

os.makedirs(CACHE_DIR, exist_ok=True)
session = requests.Session()
session.headers.update({"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/140 Safari/537.36"})

PATTERNS = {
    "Astana International University": re.compile(r"\bAstana\s+International\s+University\b", re.I),
    "Астана Халықаралық Университеті": re.compile(r"Астана\s+Халықаралық\s+Университеті", re.I),
    "AIU": re.compile(r"\bAIU\b", re.I),
}

def get(url):
    try:
        r = session.get(url, timeout=45)
        r.raise_for_status()
        r.encoding = r.apparent_encoding
        return r.text
    except Exception as e:
        print("[ERROR]", url, e)
        return None

def soup(url):
    html = get(url)
    return BeautifulSoup(html, "lxml") if html else None

def issue_links():
    s = soup(ARCHIVE_URL)
    if not s: return []
    out = set()
    for a in s.find_all("a", href=True):
        u = urljoin(ARCHIVE_URL, a["href"])
        if "/issue/view/" in u:
            out.add(u)
    return sorted(out)

def parse_issue(url):
    s = soup(url)
    if not s: return []
    title = s.find("h1").get_text(" ", strip=True) if s.find("h1") else ""
    out, seen = [], set()
    for a in s.find_all("a", href=True):
        u = urljoin(url, a["href"])
        if "/article/view/" not in u or u in seen: continue
        seen.add(u)
        t = a.get_text(" ", strip=True)
        if t:
            out.append({"issue":title, "issue_url":url, "article_url":u, "title":t})
    return out

def parse_article(item):
    s = soup(item["article_url"])
    if not s: return None
    authors = []
    for sel in [".authors .name", ".author"]:
        for x in s.select(sel):
            n=x.get_text(" ", strip=True)
            if n and n not in authors: authors.append(n)
    doi=""
    for a in s.find_all("a", href=True):
        h=a["href"]
        if "doi.org/" in h:
            doi=h.strip(); break
    pdf=""
    for a in s.find_all("a", href=True):
        h=a["href"]; txt=a.get_text(" ", strip=True).lower()
        if ".pdf" in h.lower() or "pdf" in txt or "galley" in h.lower():
            pdf=urljoin(item["article_url"], h); break
    return {**item, "authors":"; ".join(authors), "doi":doi, "pdf_url":pdf}

def filename(s):
    return re.sub(r'[\\/*?:"<>|]+', "_", s)[:130]

def download(url, title):
    if not url: return None
    path=os.path.join(CACHE_DIR, filename(title)+".pdf")
    if os.path.exists(path): return path
    try:
        r=session.get(url, timeout=90)
        r.raise_for_status()
        if not r.content.startswith(b"%PDF") and "pdf" not in r.headers.get("Content-Type","").lower():
            return None
        open(path,"wb").write(r.content)
        return path
    except Exception as e:
        print("[PDF ERROR]", url, e); return None

def pdf_text(path):
    if not path: return ""
    try:
        doc=fitz.open(path)
        text="\n".join(p.get_text("text") for p in doc)
        doc.close()
        return re.sub(r"\s+"," ",text)
    except Exception as e:
        print("[TEXT ERROR]", path, e); return ""

def mentions(text):
    found=[]
    for label,pat in PATTERNS.items():
        for m in pat.finditer(text):
            a=max(0,m.start()-350); b=min(len(text),m.end()+350)
            found.append((label,m.group(0),text[a:b]))
    return found

def create_db():
    c=sqlite3.connect(DB_FILE)
    c.execute("""CREATE TABLE IF NOT EXISTS articles(
        id INTEGER PRIMARY KEY, issue TEXT, issue_url TEXT, title TEXT,
        authors TEXT, doi TEXT, article_url TEXT, pdf_url TEXT,
        aiu_found INTEGER, aiu_types TEXT, context TEXT)""")
    c.commit(); return c

def main():
    print("="*70)
    print("PHYSICAL SCIENCES AND TECHNOLOGY - AIU PARSER")
    print("="*70)
    issues=issue_links()
    print("Issues found:", len(issues))
    articles=[]
    for u in tqdm(issues, desc="Issues"):
        articles += parse_issue(u)
        time.sleep(DELAY)
    uniq={x["article_url"]:x for x in articles}
    articles=list(uniq.values())
    print("Articles found:", len(articles))

    db=create_db()
    rows=[]
    for item in tqdm(articles, desc="Articles"):
        m=parse_article(item)
        if not m: continue
        p=download(m["pdf_url"], m["title"])
        text=pdf_text(p)
        ms=mentions(text)
        if ms:
            types="; ".join(sorted(set(x[0] for x in ms)))
            contexts="\n\n".join(f"[{x[0]}] {x[2]}" for x in ms)
            row={
                "Issue":m["issue"], "Issue URL":m["issue_url"],
                "Article":m["title"], "Authors":m["authors"], "DOI":m["doi"],
                "AIU found":"YES", "Match type":types, "Context":contexts,
                "Article URL":m["article_url"], "PDF":m["pdf_url"],
                "Scopus":"YES (journal site lists Scopus)"
            }
            rows.append(row)
            db.execute("""INSERT INTO articles(issue,issue_url,title,authors,doi,article_url,pdf_url,aiu_found,aiu_types,context)
                          VALUES(?,?,?,?,?,?,?,?,?,?)""",
                       (m["issue"],m["issue_url"],m["title"],m["authors"],m["doi"],m["article_url"],m["pdf_url"],1,types,contexts))
        time.sleep(DELAY)
    db.commit(); db.close()

    cols=["Issue","Issue URL","Article","Authors","DOI","AIU found","Match type","Context","Scopus","Article URL","PDF"]
    df=pd.DataFrame(rows, columns=cols)
    df.insert(0,"No.",range(1,len(df)+1))
    df.to_excel(EXCEL_FILE,index=False)
    print("\nDONE")
    print("AIU articles:",len(df))
    print("Output:",EXCEL_FILE)
    print("Database:",DB_FILE)

if __name__=="__main__":
    main()
