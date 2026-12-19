import re

from pact_gbm.exceptions import DataError

TCGA = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-([0-9]{2})[A-Z]?(?:-[A-Z0-9]+)*)?$")
UCSF = re.compile(r"^UCSF-PDGM-(\d+)(?:_.*)?$", re.I)


def canonical_id(value: str, mapping: dict[str, str] | None = None) -> str:
    value = value.strip().upper()
    if mapping and value in mapping:
        value = mapping[value].upper()
    match = TCGA.fullmatch(value)
    if match:
        return match[1]
    match = UCSF.fullmatch(value)
    if match:
        return f"UCSF-PDGM-{int(match[1]):04d}"
    raise DataError(f"Unrecognized patient identifier {value!r}; supply an official local mapping")


def sample_type(value: str) -> str | None:
    match = TCGA.fullmatch(value.upper())
    return match[2] if match else None


def sequence_name(name: str, aliases: dict[str, list[str]] | None = None) -> str | None:
    stem = re.sub(r"\.nii(?:\.gz)?$", "", name.replace("\\", "/").split("/")[-1].lower())
    if re.search(r"seg|mask|glistr", stem):
        return None
    if aliases is None:
        from pact_gbm.config import DataConfig
        aliases = DataConfig().sequence_aliases
    patterns = {seq: r"(?:^|[_\-])(?:"+"|".join(re.escape(alias.lower()) for alias in names)+r")$"
                for seq, names in aliases.items()}
    matches = [seq for seq, pattern in patterns.items() if re.search(pattern, stem)]
    if len(matches) > 1:
        raise DataError(f"Ambiguous MRI sequence: {name}")
    return matches[0] if matches else None
