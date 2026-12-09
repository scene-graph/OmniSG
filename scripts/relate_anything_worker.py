"""JSON-lines local worker for the existing Python 3.12 Relate Anything runtime."""
import contextlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
with contextlib.redirect_stdout(sys.stderr):
    from omnisg.operators.image_relate_anything import predict_relations
for line in sys.stdin:
    try:
        request=json.loads(line)
        with contextlib.redirect_stdout(sys.stderr):
            results,stats=predict_relations(request['image'],request['nodes'],
                request['proposals'],request['config'])
        response={'results':results,'stats':stats}
    except Exception as exc:
        response={'error':f'{type(exc).__name__}: {exc}'}
    print(json.dumps(response),flush=True)
