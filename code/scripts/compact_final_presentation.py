"""Curate the final meeting deck, retaining detail in the separate explainer.

Run only after the full builder has generated its pages and offline controls.
"""
from pathlib import Path
import json,re,io,sys,hashlib,zipfile,shutil
from pypdf import PdfReader,PdfWriter
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
B=Path(__file__).resolve().parents[2];D=B/'presentations/final'
# Remove event/day slides and duplicate data, training and interpretation pages.
KEEP=[1,2,10,4,6,7,8,18,12,14,15,16,19,23]


def main():
    archive=B/'presentations/archive/expanded_23_slides_20261207';archive.mkdir(parents=True,exist_ok=True)
    for name in ['FINAL_PRESENTATION.html','FINAL_PRESENTATION.pdf','PRESENTER_NOTES.html']:
        if not (archive/name).exists():shutil.copyfile(D/name,archive/name)
    h=(D/'FINAL_PRESENTATION.html').read_text();main=re.search(r'<main>(.*?)</main>',h,re.S)
    sections=re.findall(r'<section class="slide".*?</section>',main[1],re.S);assert len(sections)==23
    mm=re.search(r'const META=(.*?);let current=',h,re.S);meta=json.loads(mm[1]);out=[];newmeta=[]
    for new,old in enumerate(KEEP,1):
        section=sections[old-1];section=section.replace(f'id="slide-{old}"',f'id="slide-{new}"').replace(f'aria-label="Slide {old}:',f'aria-label="Slide {new}:')
        # Footer number is an SVG text object, independent of the HTML navigation.
        section=re.sub(r'(<text\b[^>]*\by="865\.58"[^>]*>)'+str(old)+r'(</text>)',lambda q:q[1]+str(new)+q[2],section)
        if old==18:
            panel='<label>Years<select id="y2020Range"><option value="2020">2020–2026</option><option value="2013">2013–2019</option><option value="2011">2011–2017 (startup)</option></select></label>'
            section=section.replace('id="y2020Panel"><div class="filters">','id="y2020Panel"><div class="filters">'+panel)
            section=section.replace('>Yearly strategy returns, 2020–2026</text>','>Yearly strategy returns</text>')
        out.append(section);newmeta.append(meta[old-1])
    h=h[:main.start(1)]+''.join(out)+h[main.end(1):]
    h=re.sub(r'const META=.*?;let current=',lambda _: 'const META='+json.dumps(newmeta).replace('</','<\\/')+';let current=',h,count=1,flags=re.S)
    h=h.replace('>1 / 23</span>',f'>1 / {len(KEEP)}</span>')
    h=h.replace("function annualMatrix(prefix,start,end){const w=", "function annualMatrix(prefix,start,end){start=+$(prefix+'Range').value;end=start===2011?2017:start+6;const w=")
    h=h.replace("for(const [prefix,start,end] of [['y2013',2013,2019],['y2020',2020,2026]]){for(const id of ['Window','Style','Group','Metric','Cost'])", "for(const [prefix,start,end] of [['y2020',2020,2026]]){for(const id of ['Window','Style','Group','Metric','Cost','Range'])")
    # Kept chart/header elements have stable IDs; only slide containers are renumbered.
    h=h.replace("document.addEventListener('keydown',e=>{if([", "document.addEventListener('keydown',e=>{if(e.target&&/^(SELECT|INPUT|TEXTAREA)$/.test(e.target.tagName))return;if([")
    (D/'FINAL_PRESENTATION.html').write_text(h)
    if Path('/System/Library/Fonts/Supplemental/Arial.ttf').exists():
        pdfmetrics.registerFont(TTFont('Arial','/System/Library/Fonts/Supplemental/Arial.ttf'))
    else:
        pdfmetrics.registerFont(pdfmetrics.Font('Arial','Helvetica','WinAnsiEncoding'))
    reader=PdfReader(D/'FINAL_PRESENTATION.pdf');assert len(reader.pages)==23;writer=PdfWriter()
    for new,old in enumerate(KEEP,1):
        page=reader.pages[old-1]
        if new>1:
            buf=io.BytesIO();c=canvas.Canvas(buf,pagesize=(1600,900));dark=old==23
            c.setFillColorRGB(*(tuple(int(('132e40' if dark else 'ffffff')[j:j+2],16)/255 for j in [0,2,4])));c.rect(1460,12,100,50,fill=1,stroke=0)
            c.setFillColorRGB(*(tuple(int(('a7bfcd' if dark else '607582')[j:j+2],16)/255 for j in [0,2,4])));c.setFont('Arial',19);c.drawRightString(1528,34.42,str(new));c.save();buf.seek(0);page.merge_page(PdfReader(buf).pages[0])
        writer.add_page(page)
    writer.add_metadata({'/Title':'ERCOT Power Forecasting — Final Meeting Presentation'})
    with (D/'FINAL_PRESENTATION.pdf').open('wb') as f:writer.write(f)
    notes=[]
    for i,p in enumerate(newmeta,1):
        import html
        notes.append('<section><h2>'+str(i)+'. '+html.escape(p['title'])+'</h2><ul>'+''.join('<li>'+html.escape(n)+'</li>' for n in p['notes'])+'</ul><h3>Sources</h3><ul>'+''.join('<li>'+html.escape(u)+'</li>' for u in p['sources'])+'</ul></section>')
    (D/'PRESENTER_NOTES.html').write_text('<!doctype html><meta charset="utf-8"><title>Presenter notes</title><style>body{font:18px/1.6 Arial;max-width:1050px;margin:40px auto;padding:0 24px;color:#233d4c}section{margin:35px 0}</style><h1>Final meeting: presenter notes</h1>'+''.join(notes))
    # Companion material remains available without adding detailed meeting slides.
    for name in ['RL_PILOT.html','RL_EXPLAINER.html']:
        p=D/name;s=p.read_text().replace('FINAL_PRESENTATION.html#slide-15','FINAL_PRESENTATION.html#slide-11');p.write_text(s)
    evidence=json.loads((D/'presentation_evidence.json').read_text());evidence['meeting_deck']=dict(slides=len(KEEP),titles=[p['title'] for p in newmeta],removed='August2019eventslide, individual-day breakdowns, duplicate explanations');(D/'presentation_evidence.json').write_text(json.dumps(evidence,indent=2))
    files=[p for p in D.iterdir() if p.suffix in ['.html','.pdf','.csv','.json'] and p.name not in ['manifest.json','FINAL_VERIFICATION.json']]
    manifest=[dict(file=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files];(D/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(D/'FINAL_PRESENTATION_PACKAGE.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[D/'manifest.json']:z.write(p,p.name)
    print('Curated meeting deck:',len(KEEP),'slides')

if __name__=='__main__':main()
