"""Research-only entry point. No unreviewed data, cameras, exports of video or installation."""
import json,sys
from .learn import Session
from release.intake.gate import Blocked
from release.intake.__main__ import quiet_decoder
def main(args):
    if len(args)!=2 or args[0] not in ('compare','fit-reviewed'):
        print('Expected compare or fit-reviewed and an approved absolute development directory.')
        return 2
    try:
        with quiet_decoder():
            result=Session().run(args[1],fit=args[0]=='fit-reviewed')
    except Blocked as exc:
        print(json.dumps(dict(status='withheld',reason=str(exc),qualification=False)))
        return 2
    except Exception:
        print('{"status":"withheld","reason":"unverified_input_or_runtime","qualification":false}')
        return 2
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    return 0
if __name__=='__main__':raise SystemExit(main(sys.argv[1:]))
