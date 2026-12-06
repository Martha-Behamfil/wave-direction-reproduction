import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / 'evidence/figure_sources'
SHORT = (1,3,6,12,24,48,72)
LONG = (120,168,240,360,540,720,4320)
LEADS = SHORT + LONG
ARCH = ("Autoformer","BiLSTM","ConvLSTM","DLinear","GRU","iTransformer","LSTM","PatchTST","TCN","TimesNet")
ARCHKEY = {"iTransformer":"itrans", "ConvLSTM":"convlstm_spatial"}
STATIONS = ("46013","46042","46059","46025","46026")
WEST_LEADS = (3,6,12,24,48,72,120,168,240,360)

def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def lead_label(lead):
    return "180 d" if int(lead)==4320 else f"{lead} h"

def archkey(arch):
    return ARCHKEY.get(arch,arch.lower())

def tab(file, index):
    return {tuple(r[k] for k in index):r for r in rows(file)}

shortall = tab(SOURCES / 'scs_short_pairs.csv', ('family', 'lead_h', 'reference', 'block_days'))
longstats = tab(SOURCES / 'scs_long_pairs.csv', ('family', 'lead_h', 'group', 'block_days'))
clim = tab(SOURCES / 'climatology_pairs.csv', ('lead_h', 'reference', 'block_days'))
west = tab(SOURCES / 'west_pair_statistics.csv', ('family', 'lead_h', 'group', 'reference', 'block_days'))
wind = tab(SOURCES / 'historical_wind_pairs.csv', ('lead_h', 'reference', 'block_days'))
m5 = tab(SOURCES / 'm5_fold_season_pairs.csv', ('family', 'group', 'block_days'))
classic = {**tab(SOURCES / 'classical_short_pairs.csv', ('lead_h', 'reference', 'block_days')),
           **tab(SOURCES / 'classical_long_pairs.csv', ('lead_h', 'reference', 'block_days'))}
folds = rows(SOURCES / 'm5_fold_config.csv')
monthly = rows(SOURCES / 'm5_monthly_mae.csv')

def sr(lead,arch,d=7):
    for label in (arch,arch.lower(),archkey(arch),"convlstm"):
        key=("SCS_R2_short_fixed_70",str(lead),label,str(d))
        if key in shortall and (label!="convlstm" or arch=="ConvLSTM"):
            return shortall[key]
    raise KeyError(arch)

def ls(lead,arch,d=7,kind="proposed_vs_residual"):
    return longstats[f"SCS_R2_{kind}_70",str(lead),archkey(arch),str(d)]

def wr(family,lead,group="ALL",reference="M0",d=7):
    return west[f"West_{family}",str(lead),group,reference,str(d)]

def cr(lead,ref,d=7):
    return clim[str(lead),ref,str(d)]

def cl(lead,ref,d=7):
    return classic[str(lead),ref,str(d)]

def num(row,key):
    return float(row[key])

def signif(row):
    return float(row["holm_p"]) < .05

def wc(lead,sigma,d=7):
    return wind[str(lead),f"sigma_{sigma}",str(d)]
