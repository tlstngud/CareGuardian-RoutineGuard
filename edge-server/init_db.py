"""
Jetson 엣지 로컬 DB 초기화 스크립트
사용법: python init_db.py   (.env 의 EDGE_DB 경로, 기본은 저장소의 jetson_edge.db)

edge/ 스크립트들도 실행할 때 테이블이 없으면 알아서 만들므로, 이 스크립트는 수동 확인용이다.
"""
from edge.common import EDGE_DB, connect


def main():
    conn = connect()
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    conn.close()
    print(f"{EDGE_DB} 준비 완료 ({len(tables)}개 테이블: {', '.join(tables)})")


if __name__ == "__main__":
    main()
