"""Keep the preview isolated from earlier runs and existing store databases."""
from pathlib import Path
import os
MARKER=".storebox-017-preview"
CONTENTS=b"aislewatch isolated preview 0.17\n"

def directory(explicit=None):
    candidate=Path(explicit or os.environ.get('AISLEWATCH_PREVIEW_HOME') or Path.home()/'.aislewatch-preview-017')
    root=candidate.expanduser().resolve()
    if root.is_relative_to((Path.home()/'.aislewatch').resolve()) or root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise RuntimeError('Use an empty private preview directory outside the application and legacy store.')
    return root

def initialize(home):
    if any(os.environ.get(key) for key in ('AISLEWATCH_DEVICE_TOKEN','AISLEWATCH_CONTROL_URL','AISLEWATCH_PHONE_ENABLED','AISLEWATCH_POS_TOKEN')):
        raise RuntimeError('Unset live services before opening the isolated preview.')
    mark=home/MARKER
    if mark.is_symlink() or (mark.exists() and (not mark.is_file() or mark.read_bytes()!=CONTENTS)):
        raise RuntimeError('Invalid preview directory marker.')
    if not mark.exists():
        if any(p.name!='.running' for p in home.iterdir()):
            raise RuntimeError('Refusing to open an existing directory. Set AISLEWATCH_PREVIEW_HOME to a new empty folder.')
        with mark.open('xb') as f:f.write(CONTENTS)
    if any(p.is_symlink() or getattr(p,'is_junction',lambda:False)() for p in home.iterdir()):
        raise RuntimeError('Linked paths are not supported in preview data.')
