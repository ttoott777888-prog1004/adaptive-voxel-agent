# 3dcubebio (v0.2.0)

로컬에서 실행되는 3D 큐브 “Bio” 엔진입니다.
브라우저(Three.js)에서 버튼으로 실행/정지하면, Python 에이전트가 큐브를 복제/이동/회전/스케일/색상 변경합니다.

v0.2.0 추가:
- **기억(Memory)**: 이전 세션에서 점수가 좋았던 정책 파라미터를 저장/로드
- **적응(Adaptation)**: 실행 중 점수 추세에 따라 정책 파라미터를 자동 조절

## 설치(개발 설치)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -U pip
pip install -e .
```

## 실행
```bash
3dcubebio run --host 127.0.0.1 --port 8000
```

브라우저: http://127.0.0.1:8000

## 로그/기억 파일
세션 폴더: `sessions/<session_id>/`
- actions.jsonl / summary.jsonl / snapshots.jsonl

전역 기억: `sessions/_memory.json`
