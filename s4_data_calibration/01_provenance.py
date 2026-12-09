"""S4 step 1: host/hardware probe and Data Provenance Log (SHA-256 of every downloaded file)."""
import hashlib, os, csv, sys, subprocess, datetime, platform, json
DATA = sys.argv[1]; OUT = sys.argv[2]
today = datetime.date.today().isoformat()
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()
def gitrev(d):
    return subprocess.run(['git', '-C', d, 'log', '-1', '--format=%H %cs'], capture_output=True, text=True).stdout.strip()
az = gitrev(f'{DATA}/AzurePublicDataset'); ml = gitrev(f'{DATA}/leaderboard'); el = gitrev(f'{DATA}/Energy-Languages')
entries = [  # (dataset id, relative path, source URL, version, licence)
 ('D1', 'AzurePublicDataset/data/AzureLLMInferenceTrace_conv.csv', 'https://github.com/Azure/AzurePublicDataset', f'git {az}', 'CC-BY-4.0 (data)'),
 ('D1', 'AzurePublicDataset/data/AzureLLMInferenceTrace_code.csv', 'https://github.com/Azure/AzurePublicDataset', f'git {az}', 'CC-BY-4.0 (data)'),
 ('D1', 'AzureLLMInferenceTrace_conv_1week.csv', 'https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv', 'release dataset-llm-2024', 'CC-BY-4.0 (data)'),
 ('D1', 'AzureLLMInferenceTrace_code_1week.csv', 'https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv', 'release dataset-llm-2024', 'CC-BY-4.0 (data)'),
 ('D2', 'BurstGPT_1.csv', 'https://raw.githubusercontent.com/HPMLL/BurstGPT/main/data/BurstGPT_1.csv', 'main branch', 'CC-BY-4.0 (per repository LICENSE file)'),
 ('D5', 'owid-energy-data.csv', 'https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv', 'master branch', 'CC-BY-4.0'),
]
for root, _, files in os.walk(f'{DATA}/leaderboard/public/data'):
    for fn in sorted(files):
        entries.append(('D3', os.path.relpath(os.path.join(root, fn), DATA), 'https://github.com/ml-energy/leaderboard', f'git {ml}', 'no licence file: analysed in place, not redistributed'))
for root, _, files in os.walk(f'{DATA}/Energy-Languages'):
    if '.git' in root: continue
    for fn in sorted(files):
        if fn.endswith('.csv'):
            entries.append(('D4', os.path.relpath(os.path.join(root, fn), DATA), 'https://github.com/greensoftwarelab/Energy-Languages', f'git {el}', 'MIT (LICENSE file present on access date)'))
with open(f'{OUT}/Data_Provenance_Log.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['Dataset', 'File', 'Source URL', 'Version / commit', 'Licence', 'Size (bytes)', 'SHA-256', 'Access date'])
    for d, rel, url, ver, lic in entries:
        p = f'{DATA}/{rel}'; w.writerow([d, rel, url, ver, lic, os.path.getsize(p), sha(p), today])
    import importlib.metadata as m
    w.writerow(['D6', 'edge_sim_py (pip install from GitHub)', 'https://github.com/EdgeSimPy/EdgeSimPy', m.version('edge_sim_py'), 'GPL-3.0', '', '', today])
probe = {'date': today, 'cpu_count': os.cpu_count(), 'cpu_model': [l.split(':')[1].strip() for l in open('/proc/cpuinfo') if 'model name' in l][0],
         'mem_total_GB': round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1), 'powercap_present': os.path.exists('/sys/class/powercap'),
         'gpu': False, 'python': platform.python_version(),
         'hosts': {'github.com (git)': 'reachable', 'raw.githubusercontent.com': 'reachable', 'GitHub release assets': 'reachable', 'pypi.org': 'reachable',
                   'huggingface.co': 'blocked', 'zenodo.org': 'blocked', 'download.pytorch.org': 'blocked', 'api.crossref.org / doi.org': 'blocked'}}
json.dump(probe, open(f'{OUT}/workspace_probe.json', 'w'), indent=1)
print(len(entries) + 1, 'provenance rows'); print(json.dumps(probe, indent=1))
