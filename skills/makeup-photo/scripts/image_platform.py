"""Platform-specific image tools; the retouching code works on normalized sRGB pixels."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


@lru_cache(maxsize=1)
def _linux_icc_directory():
    from PIL import ImageCms

    directory = tempfile.TemporaryDirectory(prefix='makeup-photo-icc-')
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB'))
    (Path(directory.name) / 'sRGB.icc').write_bytes(profile.tobytes())
    return directory


def srgb_profile():
    if sys.platform == 'darwin':
        return '/System/Library/ColorSync/Profiles/sRGB Profile.icc'
    return str(Path(_linux_icc_directory().name) / 'sRGB.icc')


def font_name():
    if sys.platform == 'darwin':
        return '/System/Library/Fonts/Supplemental/Arial.ttf'
    return 'DejaVu-Sans'


def magick_command(*args):
    montage = args[:1] == ('montage',)
    if montage:
        args = args[1:]
    if sys.platform == 'darwin' or shutil.which('magick'):
        command = ['magick', 'montage'] if montage else ['magick']
    else:
        executable = 'montage' if montage else 'convert'
        if not shutil.which(executable):
            raise FileNotFoundError('Не найден ImageMagick: установите пакет imagemagick.')
        command = [executable]
    return [*command, '-limit', 'thread', '4', *map(str, args)]


def _decode_heic(source, dest, profile):
    from PIL import ImageCms

    try:
        from pillow_heif import open_heif
    except ImportError as exc:
        raise OSError('Для HEIC установите Python-зависимости из scripts/requirements-linux.txt.') from exc

    try:
        # Use the primary image with HEIF rotation applied by libheif, not the
        # secondary images/gain map. to_pillow clears redundant EXIF orientation.
        image = open_heif(source).to_pillow().convert('RGB')
        if embedded := image.info.get('icc_profile'):
            image = ImageCms.profileToProfile(
                image, BytesIO(embedded), profile,
                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            )
    except (EOFError, OSError, RuntimeError, SyntaxError, ValueError, ImageCms.PyCMSError) as exc:
        raise ValueError(f'Не удалось декодировать HEIC: {exc}') from exc
    image.info.clear()
    image.save(dest, 'PNG', icc_profile=Path(profile).read_bytes())


def decode_png(source, dest):
    """Convert one source to sRGB PNG; on Linux also bake the orientation into pixels."""
    source, dest = Path(source), Path(dest)
    profile = srgb_profile()
    if sys.platform == 'darwin':
        subprocess.run(
            ['sips', '-M', profile, 'relative', '-s', 'format', 'png',
             str(source), '--out', str(dest)],
            check=True, capture_output=True,
        )
        return

    if source.suffix.lower() in ('.heic', '.heif'):
        _decode_heic(source, dest, profile)
        return
    # Read only the first image and apply its profile before removing metadata.
    command = magick_command(
        f'{source.resolve()}[0]', '-auto-orient', '-intent', 'relative',
        '-profile', profile, '-colorspace', 'sRGB', '+profile', '*', '-profile', profile,
        '-define', 'png:preserve-iCCP=true', f'png:{dest.resolve()}',
    )
    subprocess.run(command, check=True, capture_output=True)
