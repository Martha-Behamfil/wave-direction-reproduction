"""R3-R4 stopping rule. Pass unrounded validation scores. No test inputs."""
from decimal import Decimal
import math
BASE=16000
LIMIT=32000
EVERY=250
PATIENCE=4000
DELTA=Decimal("0.001")
def update(previous,step,score):
    """Return JSON-serialisable state. Start at step 16000 with the prefix minimum."""
    score=float(score)
    if not math.isfinite(score) or not 0<=score<=180:
        raise ValueError("Invalid validation score")
    if previous is None:
        if step!=BASE:raise ValueError("Start using the best score through 16k")
        return dict(step=BASE,anchor_step=BASE,anchor_score=score,best_score=score,
                    stop=False,patience_hit=False,cap_hit=False)
    if previous["stop"] or step!=previous["step"]+EVERY or step>LIMIT:
        raise ValueError("Missing, duplicate, or post-stop checkpoint")
    a=previous["anchor_score"]; t=previous["anchor_step"]
    best=min(score,previous["best_score"])
    if Decimal(str(a))-Decimal(str(best))>=DELTA:
        a,t=best,step
    fired=step-t>=PATIENCE
    return dict(step=step,anchor_step=t,anchor_score=a,best_score=best,
                stop=fired or step==LIMIT,patience_hit=fired,cap_hit=step==LIMIT)

def selftest():
    s=update(None,BASE,2.0)
    for step in range(16250,20001,250):s=update(s,step,1.9995)
    assert s['stop'] and s['best_score']==1.9995 and s['patience_hit']
    s=update(None,BASE,2.0)
    for step in range(16250,20001,250):s=update(s,step,1.9995 if step<20000 else 1.999)
    assert not s['stop'] and s['anchor_step']==20000
    for step in range(20250,24001,250):s=update(s,step,2.01)
    assert s['stop'] and s['patience_hit']
    s=update(None,BASE,2.0)
    for step in range(16250,32001,250):s=update(s,step,2.0-(step-16000)*0.00001)
    assert s['stop'] and s['cap_hit'] and not s['patience_hit']
    try:update(s,32250,1.5)
    except ValueError:return
    raise AssertionError('Post-stop step accepted')
if __name__=='__main__':
    selftest()
    print("PASS: plateau, cumulative gain, boundary reset, hard cap, post-stop refusal")
