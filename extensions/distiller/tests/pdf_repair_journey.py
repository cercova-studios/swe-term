"""Installed PDF journey: bounded dense input, source compounds and semantic headers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from reportlab.pdfgen import canvas
from epub_journey import inspect, NS, PNG
from pdf_model_stub import ModelStub


def convert(binary, source, output, root, model, offline=False):
    env=dict(os.environ,OPENROUTER_BASE_URL=model.url,OPENROUTER_API_KEY='fixture-placeholder',
             DISTILLER_PDF_CACHE=str(root/'cache'))
    if offline: env.pop('OPENROUTER_API_KEY')
    return subprocess.run([str(binary),str(source),'--mode','epub','--cover',str(root/'cover.png'),'-o',str(output)],
                          env=env,capture_output=True,text=True,timeout=240)


def reasoning(binary, root, model):
    root.mkdir();(root/'cover.png').write_bytes(PNG);source=root/'mixed.pdf'
    c=canvas.Canvas(str(source),pagesize=(612,792));c.setTitle('Mixed source granularity')
    expected=[]
    for page in range(4):
        c.setFont('Times-Roman',10)
        if page<2:
            for row in range(32):
                words=[f'M{page}Row{row}','worda','wordb','wordc','end.'];expected.append(' '.join(words));x=72
                for word in words:c.drawString(x,720-row*20,word);x+=c.stringWidth(word,'Times-Roman',10)+3
        else:
            text=f'Ordinary paragraph {page} retains its initial low reasoning.'
            expected.append(text);c.drawString(72,700,text)
        c.showPage()
    c.save();model.mode='dense';model.page_ranges.clear()
    result=convert(binary,source,root/'mixed.epub',root,model);assert result.returncode==0,result.stderr
    assert model.page_ranges==[(1,2),(1,2),(3,4),(3,4)],model.page_ranges
    _,docs,_,_=inspect(root/'mixed.epub');text=' '.join(''.join(d.find('h:body',NS).itertext()) for k,d in docs.items() if '/text/ch' in k)
    assert all(text.count(t)==1 for t in expected),'Mixed document lost or duplicated source text'
    receipt=json.loads(next((root/'cache').glob('*/receipt.json')).read_text())
    assert receipt['source_line_groups']>0
    assert receipt['reasoning']['draft']=='low' and receipt['reasoning']['source_line_draft']=='none'
    assert receipt['reasoning']['review']=='low' and receipt['reasoning']['retry']=='none'
    calls=model.calls;result=convert(binary,source,root/'offline.epub',root,model,offline=True)
    assert result.returncode==0 and model.calls==calls,result.stderr


def dense(binary, root, model):
    root.mkdir();(root/'cover.png').write_bytes(PNG);source=root/'dense.pdf'
    c=canvas.Canvas(str(source),pagesize=(612,792));c.setTitle('Dense source ownership')
    expected=[]
    for page in range(2):
        c.setFont('Times-Roman',4)
        for row in range(110):
            for column in range(7):
                text=f'p{page}r{row:03}c{column} evidence';expected.append(text)
                c.drawString(30+column*80,750-row*6,text)
        c.showPage()
    c.save();model.mode='dense';model.page_ranges.clear()
    output=root/'dense.epub';result=convert(binary,source,output,root,model)
    assert result.returncode==0,result.stderr
    assert model.page_ranges==[(1,1),(1,1),(2,2),(2,2)],model.page_ranges
    _,docs,_,_=inspect(output)
    text=' '.join(''.join(d.find('h:body',NS).itertext()) for k,d in docs.items() if '/text/ch' in k)
    assert all(text.count(t)==1 for t in expected),'Owned dense-source text lost or duplicated'
    calls=model.calls;result=convert(binary,source,root/'offline.epub',root,model,offline=True)
    assert result.returncode==0 and model.calls==calls,result.stderr


def repairs(binary, root, model):
    root.mkdir();(root/'cover.png').write_bytes(PNG);source=root/'repairs.pdf'
    c=canvas.Canvas(str(source),pagesize=(612,1000));c.setTitle('General reconstruction repairs')
    c.setFont('Times-Roman',12)
    lines=['Source: policy-guided, fault-tolerant and days-equivalent.',
           'Both re-cover and recover are printed.', 'Earlier re-entry and ported reports.',
           'Measured months of work.', 'policy-', 'guided behavior.', 'fault-', 'tolerant behavior.',
           'months-', 'equivalent work.', 're-', 'ported failures.', 'Ev-', 'ery ordinary word survives.',
           're-', 'cover the package.']
    for i,line in enumerate(lines):c.drawString(72,960-i*14,line)
    for y in [700,660,420]:c.line(72,y,540,y)
    c.setFont('Times-Bold',10)
    for x,text in [(80,'System'),(240,'Error-'),(410,'Latency')]:c.drawString(x,685,text)
    c.drawString(240,671,'tolerant')
    c.setFont('Times-Roman',10)
    for y,values in [(645,('Node A','Low','1 ms')),(625,('Node B','High','2 ms'))]:
        for x,text in zip([80,240,410],values):c.drawString(x,y,text)
    c.save();model.mode='repair';result=convert(binary,source,root/'repairs.epub',root,model)
    assert result.returncode==0,result.stderr
    _,docs,_,_=inspect(root/'repairs.epub')
    text=' '.join(''.join(d.find('h:body',NS).itertext()) for k,d in docs.items() if '/text/ch' in k)
    for expected in ['policy-guided behavior.','fault-tolerant behavior.','months-equivalent work.',
                     'reported failures.','Every ordinary word survives.','recover the package.']:
        assert expected in text,expected
    heads=[[''.join(th.itertext()) for th in head.findall('.//h:th',NS)] for d in docs.values() for head in d.findall('.//h:thead',NS)]
    assert ['System','Error-tolerant','Latency'] in heads,heads
    assert all(th.get('scope')=='col' for d in docs.values() for th in d.findall('.//h:thead/h:tr/h:th',NS))
    assert model.join_calls==1,model.join_calls
    cache=next((root/'cache').glob('*/receipt.json')).parent
    plans={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in cache.glob('pages-*.json')}
    before=model.join_calls;result=convert(binary,source,root/'offline.epub',root,model,offline=True)
    assert result.returncode==0 and model.join_calls==before,result.stderr
    assert all(hashlib.sha256((cache/name).read_bytes()).hexdigest()==value for name,value in plans.items())
    for p in cache.glob('joins-*.json'):
        if not p.name.endswith(('-envelope.json','-input.json')):p.unlink()
    before=model.join_calls;result=convert(binary,source,root/'missing-key.epub',root,model,offline=True)
    assert result.returncode!=0 and 'Unresolved compound pairs' in result.stderr and model.join_calls==before and not (root/'missing-key.epub').exists(),result.stderr
    model.mode='repair_invalid_joins';result=convert(binary,source,root/'invalid.epub',root,model)
    assert result.returncode!=0 and 'changed source IDs' in result.stderr and not (root/'invalid.epub').exists(),result.stderr


def reconstruction(binary, root, model):
    root.mkdir();(root/'cover.png').write_bytes(PNG)
    source=root/'columns.pdf';c=canvas.Canvas(str(source),pagesize=(612,792));c.setTitle('Word-granular columns')
    c.setFont('Times-Roman',10)
    for row in range(24):
        for x,label in [(72,'Left'),(340,'Right')]:
            head='time' if label=='Left' and row==1 else f'{label}{row:02}'
            tail=('test-' if label=='Left' else 'ISO-') if row==0 else 'end.'
            for word in [head, 'worda','wordb','wordc',tail]:
                c.drawString(x,740-row*24,word);x+=c.stringWidth(word,'Times-Roman',10)+3
            if label=='Right' and row==0:c.drawString(x,740,'9001')
    c.drawString(72,100,'native-');c.line(72,102,100,102)
    c.drawString(72,80,'continues here.')
    c.save();model.mode='source_lines'
    result=convert(binary,source,root/'columns.epub',root,model);assert result.returncode==0,result.stderr
    _,docs,_,_=inspect(root/'columns.epub')
    text=' '.join(''.join(d.find('h:body',NS).itertext()) for k,d in docs.items() if '/text/ch' in k)
    for label in ['Left','Right']:
        for row in range(24):
            if row<2:continue
            assert text.count(f'{label}{row:02} worda wordb wordc end.')==1,text
    assert text.count('Left00 worda wordb wordc test-time worda wordb wordc end.')==1,text
    assert text.count('Right00 worda wordb wordc ISO- 9001 Right01 worda wordb wordc end.')==1,text
    assert text.index('Left23') < text.index('Right00'),'Columns interleaved'
    # The underlined `native-` becomes a native graphical passage (an image with no
    # text); the prose after it must stay in the same paragraph.
    native=[p for k,d in docs.items() if '/text/ch' in k for p in d.iterfind('.//h:p',NS)
            if p.find("h:img[@class='native-passage']",NS) is not None and 'continues here.' in ''.join(p.itertext())]
    assert len(native)==1,text
    model.mode='source_lines_duplicate'
    rejected=root/'different-cache';rejected.mkdir();(rejected/'cover.png').write_bytes(PNG)
    result=convert(binary,source,root/'duplicate.epub',rejected,model)
    assert result.returncode!=0 and 'Selectable source-ID coverage' in result.stderr and not (root/'duplicate.epub').exists(),result.stderr
    model.mode='source_lines_invalid_join'
    invalid=root/'invalid-join-cache';invalid.mkdir();(invalid/'cover.png').write_bytes(PNG)
    result=convert(binary,source,root/'bad-join.epub',invalid,model)
    assert result.returncode!=0 and 'word-ending hyphen cannot be followed by a space' in result.stderr and not (root/'bad-join.epub').exists(),result.stderr
    for case in ['join','continuation']:
        model.mode=f'source_lines_fix_{case}_once';model.calls=0
        fixed=root/f'fixed-{case}-cache';fixed.mkdir();(fixed/'cover.png').write_bytes(PNG)
        result=convert(binary,source,root/f'fixed-{case}.epub',fixed,model)
        assert result.returncode==0 and model.calls==3,result.stderr
        inspect(root/f'fixed-{case}.epub')

    source=root/'structure.pdf';c=canvas.Canvas(str(source),pagesize=(612,792));c.setTitle('Cross-page structure')
    for page,lines in enumerate([
        [(20,'Main Chapter'),(14,'A section'),(12,'A known topic'),(12,'Another known topic'),(14,'A peer section'),(12,'A narrower topic'),(10,'1. First ingredient'),(10,'First explanation.'),(10,'2. Second ingredient'),(10,'Second explanation.')],
        [(10,'3. Third ingredient'),(10,'Third explanation.'),(10,'The next step will require')],
        [(10,'extensive cooperation across boundaries.')],
    ]):
        for index,(size,text) in enumerate(lines):c.setFont('Times-Roman',size);c.drawString(72,740-index*50,text)
        c.showPage()
    c.save();model.mode='structure'
    result=convert(binary,source,root/'structure.epub',root,model);assert result.returncode==0,result.stderr
    _,docs,_,_=inspect(root/'structure.epub')
    assert any(''.join(h.itertext())=='A narrower topic' for d in docs.values() for h in d.findall('.//h:h3',NS))
    assert sum(len(d.findall('.//h:div[@role="listitem"]',NS)) for d in docs.values())==3
    text=' '.join(''.join(d.find('h:body',NS).itertext()) for k,d in docs.items() if '/text/ch' in k)
    assert 'require extensive cooperation' in text,text


def fallback(binary,root,model):
    root.mkdir();source=root/'fallback.pdf';c=canvas.Canvas(str(source),pagesize=(612,792))
    for page in range(3):
        c.setFont('Times-Roman',10)
        for row in range(28):
            words=(['The','next','step','will','require'] if (page,row)==(0,27) else
                   ['extensive','cooperation','across','boundaries.','Then'] if (page,row)==(1,0) else
                   [f'Page{page}Row{row}','worda','wordb','wordc','end.'])
            x=72
            for word in words:c.drawString(x,740-row*20,word);x+=c.stringWidth(word,'Times-Roman',10)+3
        c.showPage()
    c.save()
    for stage in ['draft','review']:
        case=root/stage;case.mkdir();(case/'cover.png').write_bytes(PNG)
        model.mode=f'source_lines_{stage}_fallback';model.page_ranges.clear()
        result=convert(binary,source,case/'book.epub',case,model)
        assert result.returncode==0,result.stderr
        assert model.page_ranges==[(1,2)]*(3 if stage=='draft' else 4)+[(1,1)]*2+[(2,3)]*2,model.page_ranges
        _,docs,_,_=inspect(case/'book.epub')
        text=' '.join(''.join(d.find('h:body',NS).itertext()) for k,d in docs.items() if '/text/ch' in k)
        assert 'will require extensive cooperation' in text,text
        assert all(text.count(f'Page{p}Row{r} ')==1 for p in range(3) for r in range(28) if (p,r) not in [(0,27),(1,0)]),text
        calls=model.calls;result=convert(binary,source,case/'offline.epub',case,model,offline=True)
        assert result.returncode==0 and model.calls==calls,result.stderr
    case=root/'transport';case.mkdir();(case/'cover.png').write_bytes(PNG)
    model.mode='source_lines_transport_failure';model.page_ranges.clear()
    result=convert(binary,source,case/'book.epub',case,model)
    assert result.returncode!=0 and model.page_ranges==[(1,2)] and not (case/'book.epub').exists(),result.stderr


def patches(binary,root,model):
    root.mkdir();source=root/'patches.pdf';c=canvas.Canvas(str(source),pagesize=(612,792));c.setTitle('Bounded repair journey')
    for i,line in enumerate(['Heading','First paragraph.','Second paragraph.','Untouched paragraph.']):
        c.setFont('Times-Roman',18 if i==0 else 12);c.drawString(72,740-i*40,line)
    c.save()
    for mode in ['patch_draft','patch_review','patch_malformed','patch_length','patch_continuation','patch_overlap','patch_duplicate']:
        case=root/mode;case.mkdir();(case/'cover.png').write_bytes(PNG);model.mode=mode;model.calls=0;model.reviews=0
        result=convert(binary,source,case/'book.epub',case,model)
        if mode in ('patch_overlap','patch_duplicate'):
            assert result.returncode!=0 and model.calls==3 and not (case/'book.epub').exists(),result.stderr
        else:
            assert result.returncode==0 and model.calls==4,result.stderr
            assert model.reviews==(3 if mode=='patch_review' else 2 if mode=='patch_continuation' else 1),(mode,model.reviews)
            _,docs,_,_=inspect(case/'book.epub');text=' '.join(''.join(d.itertext()) for d in docs.values())
            for line in ['First paragraph.','Second paragraph.','Untouched paragraph.']:assert text.count(line)==1,text
            calls=model.calls;result=convert(binary,source,case/'offline.epub',case,model,offline=True)
            assert result.returncode==0 and model.calls==calls,result.stderr


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binary',type=Path,required=True);args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='distiller-repair-') as directory,ModelStub() as model:
        root=Path(directory);reasoning(args.binary.resolve(),root/'reasoning',model);dense(args.binary.resolve(),root/'dense',model);repairs(args.binary.resolve(),root/'repairs',model);reconstruction(args.binary.resolve(),root/'reconstruction',model);fallback(args.binary.resolve(),root/'fallback',model);patches(args.binary.resolve(),root/'patches',model)
    print('PDF repair journey passed: dense ownership, adaptive replay, compounds, header cells and rejected join IDs.')


if __name__=='__main__':main()
