# 3dcubebio (v0.2.0)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**적응형 복셀 에이전트(Adaptive Voxel Agent)** 엔진입니다.
브라우저(Three.js) 기반의 시각화와 Python 기반의 지능형 에이전트가 실시간으로 상호작용합니다.

## ✨ 주요 기능 (v0.2.0)
* **시각화 (Visualization):** Three.js InstancedMesh를 활용한 고성능 3D 렌더링
* **기억 (Memory):** 이전 세션에서 성과가 좋았던 파라미터를 기억하고 로드
* **적응 (Adaptation):** 실행 중 점수 추세에 따라 AI가 정책 파라미터를 실시간 자동 조절
* **설명 가능성 (XAI):** AI의 탐색(Probe) 과정과 결정 로직을 시각적으로 표현

---

## 🚀 빠른 실행 (Windows 사용자)
복잡한 설치 과정 없이 바로 실행하고 싶다면, 포함된 배치 파일을 사용하세요.

1.  이 저장소를 다운로드(ZIP)하고 압축을 풉니다.
2.  폴더 내의 **`RUN_WINDOWS.bat`** 파일을 더블 클릭합니다.
    * *알아서 가상환경을 만들고, 라이브러리를 설치하고, 서버를 실행합니다.*
3.  브라우저가 열리면 **[실행]** 버튼을 누르세요.

---

## 🛠 개발자 설치 (Developer Setup)
직접 터미널에서 제어하거나 코드를 수정하려면 아래 절차를 따르세요. (Python 3.10+ 필요)

### 1. 설치
```bash
# 가상환경 생성
python -m venv .venv

# 가상환경 활성화 (Windows)
.venv\Scripts\activate
# 가상환경 활성화 (macOS/Linux)
# source .venv/bin/activate

# 패키지 설치 (Editable 모드)
pip install -U pip
pip install -e .
