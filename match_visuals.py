"""Plain cricket statistics and shareable graphics, generated from verified match data."""
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BLUE, GOLD, NAVY, TEAL = "#3986ff", "#ffc34a", "#0b1930", "#53dfb2"

def match_stats(matches, a, b, ground):
    m = matches.sort_values(["date", "team_a", "team_b", "match_id"])
    hist = {t:m[(m.team_a == t) | (m.team_b == t)] for t in (a,b)}
    pair = m[((m.team_a == a) & (m.team_b == b)) | ((m.team_a == b) & (m.team_b == a))]
    return hist, pair, {t:hist[t][hist[t].venue == ground] for t in (a,b)}

def wins(rows, team):
    return int((rows.winner == team).sum())

def font(size, bold=False):
    options = [
        Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
        Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf"),
    ]
    for p in options:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size=size)

def cards(matches, result, default=True):
    a,b = result["team_a"],result["team_b"]
    hist,pair,_ = match_stats(matches,a,b,result["venue"])
    recent={t:hist[t].tail(10) for t in (a,b)}
    h2h=pair.tail(10)
    p=result["probability_a"]
    from datetime import date
    day=date.fromisoformat(result["date"]).strftime("%d %b %Y")
    fixture=f"{day}  |  {result['venue']}" if default else f"Scenario  |  {day}  |  {result['venue']}"
    def frame(title, label):
        im=Image.new("RGB",(1080,1350),NAVY)
        d=ImageDraw.Draw(im)
        d.rounded_rectangle((50,50,1030,1300),radius=32,outline="#2f4565",width=3)
        d.rectangle((54,53,1026,65),fill=BLUE)
        d.text((85,100),"THE CRICKET DECODED",font=font(27,True),fill=TEAL)
        d.text((85,151),fixture,font=font(23),fill="#b6c8e0")
        def fit(text,x,y,maxw,size,fill,bold=True):
            while size>18 and d.textlength(text,font=font(size,bold))>maxw:
                size-=2
            d.text((x,y),text,font=font(size,bold),fill=fill)
        fit(f"{a} vs {b}",85,217,910,57,"#ffffff")
        d.text((85,320),label,font=font(27,True),fill=GOLD)
        fit(title,85,380,910,54,"#ffffff")
        d.line((85,1170,995,1170),fill="#2f4565",width=2)
        d.text((85,1197),"Pre-match data | Cricsheet, BCCI & Cricbuzz",font=font(23),fill="#b6c8e0")
        d.text((85,1237),"@thecricket__decoded",font=font(23,True),fill=TEAL)
        return im,d,fit
    def finish(im):
        stream=BytesIO(); im.save(stream,format="PNG"); return stream.getvalue()
    def team_row(d,fit,t,value,denom,y,color,label):
        fit(t,85,y,570,34,"#e8f2ff")
        val=label
        d.text((995,y),val,font=font(38,True),fill=color,anchor="ra")
        d.rounded_rectangle((85,y+60,995,y+93),radius=16,fill="#273952")
        if denom and value>0:
            d.rounded_rectangle((85,y+60,85+max(28,910*value/denom),y+93),radius=16,fill=color)
    output=[]
    im,d,fit=frame("My match winner pick","MATCH PREDICTION")
    pick=a if p>0.5 else b if p<0.5 else "No clear favourite"
    fit(pick,85,475,910,102,BLUE if p>0.5 else GOLD if p<0.5 else "#ffffff")
    team_row(d,fit,a,p,1,665,BLUE,f"{p:.1%}")
    team_row(d,fit,b,1-p,1,835,GOLD,f"{1-p:.1%}")
    d.text((85,1010),"Model estimate, not a guaranteed result.",font=font(26),fill="#b6c8e0")
    d.text((85,1053),"Assumes the match has a winner.",font=font(26),fill="#b6c8e0")
    output.append(("01-match-winner.png",finish(im)))
    im,d,fit=frame("Who's in better form?","RECENT FORM")
    for t,y,color in [(a,535,BLUE),(b,765,GOLD)]:
        n=len(recent[t]); w=wins(recent[t],t)
        team_row(d,fit,t,w,n,y,color,f"{w}/{n} wins" if n else "No data")
        for i,r in enumerate(recent[t].itertuples()):
            x=85+i*70
            win=r.winner==t
            d.rounded_rectangle((x,y+115,x+56,y+168),radius=10,fill="#194b43" if win else "#65334a")
            d.text((x+28,y+141),"W" if win else "L",anchor="mm",font=font(23,True),fill=TEAL if win else "#ffa0ad")
    d.text((85,1020),"Last 10 completed matches with a winner",font=font(26),fill="#b6c8e0")
    d.text((85,1060),"W = win   L = loss   |   Oldest to latest",font=font(23),fill="#b6c8e0")
    output.append(("02-recent-form.png",finish(im)))
    im,d,fit=frame("The head-to-head record","MATCH-UP STAT")
    n=len(h2h)
    for t,y,color in [(a,540,BLUE),(b,785,GOLD)]:
        w=wins(h2h,t)
        team_row(d,fit,t,w,n,y,color,f"{w}/{n} wins" if n else "No data")
    d.text((85,1010),f"Last {n} meetings with a winner in our dataset",font=font(26),fill="#b6c8e0")
    d.text((85,1053),"Past results do not guarantee today's outcome.",font=font(24),fill="#b6c8e0")
    output.append(("03-head-to-head.png",finish(im)))
    return output
