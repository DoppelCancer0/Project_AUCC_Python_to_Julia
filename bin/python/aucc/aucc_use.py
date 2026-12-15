"""
    The various Prints put in this script are there to breakdown the runtime phases for debug purposes;
"""

print("Package Installation")

import importlib.metadata, subprocess, sys

required  = {'scikit-learn','numpy', 'scipy'}
installed = installed = {
    pkg.metadata["Name"].lower().replace("_", "-")
    for pkg in importlib.metadata.distributions()
    if pkg.metadata.get("Name")
}
missing   = required - installed

if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--upgrade', 'pip'])
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])

print("AUCC Import from GitHub")

import importlib.util, urllib.request

def import_from_github_aucc(raw_url, module_name="github_module"):

    with urllib.request.urlopen(raw_url) as response:
        code = response.read().decode("utf-8")

    spec = importlib.util.spec_from_loader(
        module_name,
        loader=None
    )

    module = importlib.util.module_from_spec(spec)

    exec(code, module.__dict__)

    return module

url = (
    "https://raw.githubusercontent.com/"
    "DoppelCancer0/Project_AUCC_Python_to_Julia/"
    "main/src/python/aucc/aucc.py"
)

remote_script = import_from_github_aucc(url, module_name="github_module")

aucc = remote_script.aucc

print("Package Import Phase")

from sklearn import datasets
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

import numpy as np

# As usage example, we use the same code employed for Silhouette in scikit-learn
# available at: https://scikit-learn.org/stable/modules/clustering.html#silhouette-coefficient

print("Variable Creation Phase")

X, y = datasets.load_iris(return_X_y=True)

#this function here is for normalization of data
X_scaled = StandardScaler().fit_transform(X)

dbscan_model = DBSCAN(
    eps=0.3,
    min_samples=1,
    metric='euclidean'
)

labels = dbscan_model.fit_predict(X_scaled)

print("Cluster Noise Control")

mask = labels != -1

X_clustered = X_scaled[mask]
labels_clustered = labels[mask]

n_clusters = len(set(labels_clustered))

print("Printing Results")

print("Number of Clusters: ", n_clusters)
print("Number of Nodes: ", np.sum(labels != -1))
print("Number of Noise Points: ", np.sum(labels == -1))

if 1 < n_clusters < len(labels_clustered):
    
    score = aucc(
        X_clustered,
        labels_clustered,
        metric = 'euclidean'
    )
    
    print("AUCC Score is: ", score)

else:
    print("AUCC Score couldn't be calculated: Number of Clusters not valid")

print("End Execution")

