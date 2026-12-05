# Stack ML « Breast Cancer » sur Kubernetes

[![CI](https://github.com/fzlmn/breast-cancer-ml-k8s/actions/workflows/ci.yml/badge.svg)](https://github.com/fzlmn/breast-cancer-ml-k8s/actions/workflows/ci.yml)
[![CD](https://github.com/fzlmn/breast-cancer-ml-k8s/actions/workflows/cd.yml/badge.svg)](https://github.com/fzlmn/breast-cancer-ml-k8s/actions/workflows/cd.yml)

Application d'aide au diagnostic du cancer du sein, déployée sur Kubernetes (Minikube) puis automatisée avec GitHub Actions. Projet réalisé dans le cadre du TP « Déployer une stack ML » (cours Cloud, Ch6).

Deux modèles sont entraînés sur le jeu de données **Breast Cancer Wisconsin** (569 tumeurs, 30 mesures) :

- une **classification** : la tumeur est-elle maligne ou bénigne ?
- une **régression** : prédire la surface moyenne de la tumeur (`mean area`).

> Outil pédagogique, pas un dispositif médical.

Le projet s'est déroulé en trois étapes, décrites ci-dessous dans l'ordre :

1. [**Partie A** – déployer la stack](#partie-a--déployer-la-stack)
2. [**Partie B** – l'exploiter](#partie-b--exploiter-la-stack) : sondes, ressources, configuration à chaud, autoscaling, mise à jour, pannes
3. [**CI/CD** – l'automatiser](#cicd-avec-github-actions) avec GitHub Actions

---

## Architecture

```mermaid
flowchart LR
    user([Navigateur]) -->|http://bc.local| ing[Ingress nginx]
    ing -->|/| front[bc-front<br/>Streamlit]
    ing -->|/api| api[bc-api<br/>FastAPI · 2 à 6 Pods]
    front -->|http://bc-api:8000| api
    api -->|modèles| minio[(MinIO<br/>stockage S3)]
    api -->|compteurs + cache| redis[(Redis « base »)]
    job[Job bc-train] -->|dépose models/v1, v2| minio
```

| Composant | Objet Kubernetes | Rôle |
|---|---|---|
| `bc-front` | Deployment + Service ClusterIP :80 | Interface Streamlit, appelle l'API en interne |
| `bc-api` | Deployment + Service :8000 + HPA | Charge les modèles depuis MinIO, prédit, compte dans Redis |
| `bc-train-v1` / `v2` | Job | Entraîne les modèles et les dépose dans MinIO |
| `minio` | Deployment + Service :9000/:9001 | Stockage objet compatible S3 |
| `redis` (Service `base`) | Deployment + Service :6379 | Compteurs de prédictions et cache |
| `bc-ingress` | Ingress nginx | Point d'entrée unique `http://bc.local` |

Toute la configuration est externalisée : ConfigMaps `ml-config` (variables) et `model-config` (fichier de seuil), Secrets `minio-secret` et `api-secret`. Rien n'est écrit en dur dans les images.

## Structure du dépôt

```
app/
  api/        API FastAPI (main.py, Dockerfile)
  front/      Interface Streamlit
  trainer/    Script d'entraînement (scikit-learn)
k8s/
  00-pod-api.yaml           un Pod seul (démonstration de ses limites)
  01-secrets.yaml           NON versionné (.gitignore) – voir « Démarrage »
  02-configmaps.yaml        ml-config + model-config
  03-minio.yaml             MinIO
  04-train-job-v1.yaml      Job d'entraînement v1 (LogisticRegression + Ridge)
  05-redis.yaml             Redis + Service « base »
  06-api.yaml               API v1 (sondes, ressources, RollingUpdate)
  07-front.yaml             Front Streamlit
  08-ingress.yaml           Ingress bc.local
  09-hpa.yaml               Autoscaler 2 → 6 Pods (50 % CPU)
  10-load-generator.yaml    Générateur de charge pour l'HPA
  11-train-job-v2.yaml      Job d'entraînement v2 (RandomForest)
  12-api-v2.yaml            API v2 (bc-api:2.0 + modèles v2)
  pannes/                   3 pannes volontaires pour le diagnostic
scripts/                    build des images, tests de l'API
.github/workflows/          ci.yml, cd.yml
```

## Démarrage

Prérequis : Docker Desktop, Minikube, kubectl (Windows / PowerShell).

```powershell
# 1. Cluster et addons
minikube start
minikube addons enable ingress
minikube addons enable metrics-server

# 2. Images (construites localement, chargées dans Minikube)
.\scripts\build-images.ps1
minikube image ls | findstr bc-

# 3. Secrets (le fichier 01-secrets.yaml n'est pas dans Git)
kubectl create secret generic minio-secret --from-literal=MINIO_ACCESS_KEY=<utilisateur> --from-literal=MINIO_SECRET_KEY=<mot-de-passe>
kubectl create secret generic api-secret --from-literal=API_KEY=<cle-api>

# 4. La stack, dans l'ordre
kubectl apply -f k8s/02-configmaps.yaml -f k8s/03-minio.yaml
kubectl rollout status deployment/minio
kubectl apply -f k8s/04-train-job-v1.yaml
kubectl wait --for=condition=complete job/bc-train-v1 --timeout=600s
kubectl apply -f k8s/05-redis.yaml -f k8s/06-api.yaml -f k8s/07-front.yaml -f k8s/08-ingress.yaml

# 5. Accès : ajouter "127.0.0.1 bc.local" au fichier hosts, puis (terminal administrateur)
minikube tunnel
curl.exe http://bc.local/api/info
```

L'interface est alors disponible sur **http://bc.local**.

---

## Partie A – Déployer la stack

La stack a été construite étape par étape avec la méthode **GMA** : **G**énérer un squelette (`kubectl … --dry-run=client -o yaml`), le **M**odifier, l'**A**ppliquer (`kubectl apply -f`). Le fichier YAML reste toujours la référence.

| Étape | Ce qui a été fait | Ce qu'on a observé |
|---|---|---|
| Préparation | Build des 4 images, `minikube image load` | Minikube a son propre stock d'images : sans `image load` (et avec `imagePullPolicy: IfNotPresent`), les Pods ne trouvent pas les images. `bc-api:1.0` et `2.0` ne diffèrent que par `APP_VERSION`, gravée dans l'image. |
| Pod seul | `00-pod-api.yaml` | Le Pod est « 1/1 Running » mais ne peut pas prédire (`Failed to resolve 'minio'`), et une fois supprimé il ne revient pas : il faut un Deployment. |
| Secrets, ConfigMaps | `01`, `02` | Configuration hors des images ; un Secret n'est qu'encodé en base64. |
| MinIO | `03-minio.yaml` | Variables renommées via `secretKeyRef` ; stockage `emptyDir` (perdu si le Pod est recréé). |
| Entraînement | `04-train-job-v1.yaml` (Job) | Accuracy 0,9825, F1 0,9861, R² 0,9952, MAE 15,37. Modèles déposés dans `models/v1/`. |
| Redis | `05-redis.yaml` | Deployment `redis`, Service `base` : c'est le nom du Service que l'API utilise (DNS du cluster). |
| API | `06-api.yaml` (3 réplicas) | Le Service répartit la charge entre les Pods ; les compteurs sont partagés via Redis. |
| Front, Ingress | `07`, `08` | `/api` → API, `/` → front (préfixe le plus long). Le front appelle l'API en interne par `http://bc-api:8000`. |

## Partie B – Exploiter la stack

### Sondes et ressources

| Conteneur `api` | Configuration |
|---|---|
| startupProbe | `GET /health`, 2 s × 30 (60 s pour démarrer) |
| livenessProbe | `GET /health`, 10 s × 3 → redémarrage si l'API est bloquée |
| readinessProbe | `GET /ready`, 5 s × 2 → retrait du Service si modèles absents ou Redis injoignable |
| resources | requests 100m / 256Mi, limits 500m / 512Mi (QoS Burstable) |

Le front, MinIO et Redis ont aussi leurs sondes (httpGet, `exec redis-cli ping`, `tcpSocket`) et leurs ressources.

Trois expériences l'ont vérifié :

- **Readiness (Redis arrêté)** : les Pods API passent à `0/1`, le Service n'a plus d'endpoint (503), **aucun redémarrage** ; ils reviennent seuls quand Redis revient.
- **Liveness (API bloquée via `/api/admin/break-health`)** : le conteneur est redémarré **≈ 31 s** après la panne (3 × 10 s).
- **Ressources** : `kubectl top pods`, `describe node` (requests réservées), classe QoS.

### Configuration à chaud

Le seuil `threshold_malin` est un **fichier** monté depuis un ConfigMap : passé de 0,5 à 0,05, il a été pris en compte en **≤ 37 s sans aucun redémarrage** (un exemple bénin à 8,54 % devient « malin »). À l'inverse, une **variable d'environnement** (`LOG_LEVEL`) n'est relue qu'après `kubectl rollout restart`.

### Autoscaling

`09-hpa.yaml` : de 2 à 6 Pods, cible 50 % du CPU demandé. Sous la charge de `10-load-generator.yaml`, l'utilisation est montée à **227 %** et l'HPA est passé de **2 à 4 puis 6 Pods**, avant de redescendre après la fenêtre de stabilisation de 5 minutes.

### Mise à jour v2 et retour arrière

| Métrique | v1 (LogisticRegression / Ridge) | v2 (RandomForest) |
|---|---|---|
| Accuracy | **0,9825** | 0,9561 |
| F1 | **0,9861** | 0,9655 |
| R² | 0,9952 | **0,9981** |
| MAE | 15,37 | **7,69** |

La v2 (`12-api-v2.yaml`) a été déployée en **rolling update** (`maxSurge: 1`, `maxUnavailable: 0`) **sans aucune erreur** côté client, puis annulée par `kubectl rollout undo` car elle classe moins bien. `MODEL_VERSION` est écrite dans le template du Deployment pour que l'image et les modèles reviennent ensemble lors d'un rollback.

### Diagnostic de pannes (`k8s/pannes/`)

| Panne | Symptôme | Où regarder | Cause |
|---|---|---|---|
| 1 | `ErrImagePull` / `ImagePullBackOff` | `describe pod` → Events | Tag d'image inexistant (`bc-api:2.1`) |
| 2 | `Running` mais `0/1`, 0 redémarrage | Events (404), `logs`, `endpoints` | Readiness sur un mauvais chemin (`/readyz`) |
| 3 | `OOMKilled` / `CrashLoopBackOff`, exit 137 | `describe pod` → Last State | Limite mémoire trop basse (96Mi) |

Dans les trois cas, la stratégie de mise à jour a limité l'impact à un seul Pod défectueux, sans interruption de service, et `kubectl rollout undo` a rétabli la situation.

---

## CI/CD avec GitHub Actions

| Workflow | Déclencheur | Runner | Étapes |
|---|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | chaque push et pull request | GitHub `ubuntu-latest` | Minikube jetable → build des 3 images dans Minikube → Secrets depuis les secrets GitHub → déploiement dans l'ordre → test de fumée (`/api/info` + une prédiction) |
| [`cd.yml`](.github/workflows/cd.yml) | CI réussie sur `main` (`workflow_run`) | **auto-hébergé** (le PC avec Minikube) | build `bc-api:<sha>` → `minikube image load` → rolling update → test via `bc.local` (vérifie que `app_version` = commit) → `rollout undo` si échec |

Un runner du cloud ne peut pas joindre un Minikube local, d'où le runner auto-hébergé pour le déploiement. Chaque version déployée est traçable jusqu'à son commit : dans `/api/info` (`app_version`) et dans `kubectl rollout history` (`change-cause`).

### Mise en place

1. Secrets du dépôt (Settings › Secrets and variables › Actions) : `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `API_KEY`.
2. Runner auto-hébergé (Settings › Actions › Runners) installé dans `C:\actions-runner`, lancé avec `.\run.cmd` sous le compte de l'utilisateur (pas en service), pour qu'il utilise son `kubectl` et son Minikube.
3. Avant un push sur `main` : Minikube démarré et `minikube tunnel` actif.

### Adaptations par rapport au modèle de départ

- Conteneur ciblé par `kubectl set image` : `api` (nom réel dans `06-api.yaml`).
- Shell `powershell` explicite sur le runner Windows (PowerShell 7 absent).
- Commit déployé = `github.event.workflow_run.head_sha` (celui que la CI a testé).
- Test de fumée qui vérifie la **version** servie, pas seulement le code HTTP.
- `container-runtime: docker` pour Minikube en CI (le runtime containerd par défaut empêche `docker-env`).
- Déploiement uniquement après un `push` (jamais une pull request), un seul à la fois.

### Problèmes rencontrés

- **Build CI en échec** : Minikube démarrait avec containerd → corrigé par `container-runtime: docker`.
- **Runner bloqué** : le fuseau « Morocco Standard Time » fait planter .NET (`un-representable DateTime`), puis une horloge décalée d'une heure en UTC faisait rejeter les jetons du runner (message trompeur « registration deleted »). Corrigé en changeant de fuseau et en resynchronisant l'horloge.

### Le pipeline en action

| Commit | Contenu | CI | CD | Version en ligne |
|---|---|---|---|---|
| `6342a68` | Dépôt initial | ❌ (containerd) | ignorée | 1.0 |
| `b537c5a` | Runtime Docker pour la CI | ✅ | ✅ | `b537c5a` |
| `07d58a3` | Démo : `/ready` cassé | ❌ | ignorée | `b537c5a` (inchangée) |
| `f8694d3` | Revert de la démo | ✅ | ✅ | `f8694d3` |

Une version cassée est arrêtée par la CI avant d'atteindre le cluster ; une version validée est déployée automatiquement, sans coupure. Historique complet dans l'onglet [Actions](https://github.com/fzlmn/breast-cancer-ml-k8s/actions).

---

## Compte rendu

Le compte rendu détaillé du TP (réponses aux questions, captures d'écran) est remis séparément à l'enseignant.
