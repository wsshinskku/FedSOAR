# FedSOAR

**Federated Learning under Client Heterogeneity via Soft Overlap-Aware Relations**

[English](README.md) · [알고리즘](docs/IMPLEMENTATION_NOTES.md) · [데이터 분할](docs/STRUCTURED_PARTITIONS.md) · [실험 방법](docs/REPRODUCIBILITY.md)

FedSOAR는 레이블 분포와 특징 분포를 함께 사용해 클라이언트 사이의 관계를 학습합니다. 각 클라이언트가 여러 군집에 부분적으로 속할 수 있도록 소속 확률을 추정하고, 이 확률을 이용해 일부 클라이언트의 업데이트를 하나의 전역 모델에 반영합니다.

## 빠른 실행

Python 3.10 이상을 사용합니다. 저장소 최상위 디렉터리에서 가상 환경을 활성화하고 다음 명령을 실행합니다.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
python -m fedsoar partition --config configs/smoke.yaml --output runs/split
python -m fedsoar train --config configs/smoke.yaml --run-dir runs/smoke-check
```

위 예제에서는 합성 이미지를 사용합니다. `partition`은 학습 없이 데이터 분할 결과만 저장합니다. `train`은 같은 설정과 시드로 분할을 다시 생성한 뒤 학습과 평가를 수행합니다. 출력 경로는 실행마다 새로 지정합니다.

## 데이터 분할

| 데이터셋 | 기본 설정 파일 | 클라이언트당 학습 표본 |
|---|---|---:|
| CIFAR-100 | [cifar100.yaml](configs/cifar100.yaml) | 250개 |
| Tiny-ImageNet | [tiny-imagenet.yaml](configs/tiny-imagenet.yaml) | 500개 |
| STL-10 | [stl10.yaml](configs/stl10.yaml) | 20개 |
| Digits-Five | [digits-five.yaml](configs/digits-five.yaml) | 가장 작은 도메인을 기준으로 균등 배정 |

구조적 분할은 클라이언트 200명을 40명씩 5개 그룹에 배정합니다. [논문의 혼합 행렬](docs/STRUCTURED_PARTITIONS.md)에 따라 각 그룹에 인접 클래스 블록의 이미지를 섞고, 그룹별로 강도 0.15의 RGB 변화를 적용합니다. 무작위 분할은 기본 농도 0.3의 디리클레 분포를 사용합니다. Digits-Five는 각 도메인을 40명에게 나누며 모델에 도메인 ID를 전달하지 않습니다.

```bash
fedsoar partition --config configs/cifar100.yaml --output runs/structured
fedsoar partition --config configs/cifar100-random.yaml --output runs/random
fedsoar partition --config configs/stl10.yaml --set data.stress=shift --output runs/shift
```

학습 표본 인덱스는 `partition.json`, 클라이언트별 평가 인덱스는 `local_test.json`, 라운드별 참여자는 `participation.json`, 분포 변화 시점과 대상은 `stress.json`에 저장됩니다.

## 학습과 평가

기본 설정에서는 매 라운드 20명이 참여합니다. 레이블 히스토그램과 특징 요약을 이용해 5라운드마다 두 거리의 혼합 가중치를 갱신합니다. 10라운드마다 관계 그래프와 VGAE 임베딩을 갱신하고 20라운드마다 GMM으로 군집 소속 확률을 추정합니다. [업데이트 집계](src/fedsoar/methods/aggregation.py)는 전체 200명의 군집 비중과 해당 라운드 참여자 20명의 군집별 평균을 결합합니다.

```bash
fedsoar train --config configs/cifar100.yaml --set experiment.seed=0
python scripts/run_seeds.py --config configs/cifar100.yaml --count 50 --dry-run
```

첫 명령은 300라운드를 학습합니다. 두 번째 명령은 50회 실험에 사용할 명령을 출력합니다. 실제 반복 실행은 `--dry-run`을 빼고, 기존 실험과 출력 경로가 겹치지 않도록 설정합니다. 전역 성능은 전체 평가 데이터의 클래스별 정확도를 평균하고, 로컬 성능은 각 클라이언트의 평가 정확도에 같은 가중치를 줍니다.
