from __future__ import annotations

import hashlib#哈希标准计算库
import json
import os
import re
import sqlite3
import tempfile

from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterator, Mapping

class EventType(StrEnum):
    RAG_QUERY_STARTED = "rag_query_started"
    RAG_QUERY_FINISHED = "rag_query_finished"
    RAG_SELECTION = "rag_selection"
    RAG_PREPARED = "rag_prepared"
    CONTEXT_COMPRESSION = "context_compression"
    BRANCH_SUMMARY_SCOPE = "branch_summary_scope"
    BRANCH_SUMMARY_STARTED = "branch_summary_started"
    BRANCH_SUMMARY_FINISHED = "branch_summary_finished"
    BRANCH_SUMMARY_BATCH_STARTED = "branch_summary_batch_started"
    BRANCH_SUMMARY_BATCH_FINISHED = "branch_summary_batch_finished"
    BRANCH_SUMMARY_POLICY = "branch_summary_policy"
    ROLLBACK_PREPARED = "rollback_prepared"
    ROLLBACK_COMPRESSION = "rollback_compression"
    ROUND_SNAPSHOT = "round_snapshot"
    ROUND_SNAPSHOT_REVIEW = "round_snapshot_review"
    ROUND_SNAPSHOT_REVIEW_GRADE = "round_snapshot_review_grade"
    """
    Python 高级语法：StrEnum

    StrEnum 同时拥有 Enum 和 str 的性质。

    好处：
    1. 避免在代码各处手写 "tool_result"；
    2. IDE 可以自动补全；
    3. 写入 SQLite 时仍然可以使用字符串值。
    """

    SYSTEM_MESSAGE="system_message"
    USER_MESSAGE="user_message"
    ASSISTANT_MESSAGE="assistant_message"

    TOOL_CALL="tool_call"
    TOOL_RESULT="tool_result"
    FACT_EVIDENCE = "fact_evidence"

    STATE_CHANGE="state_change"
    CHECKPOINT="checkpoint"

    MESSAGE_SNAPSHOT="message_snapshot"
    MESSAGE_ARCHIVE="message_archive"
    MODEL_CALL_STARTED="model_call_started"
    MODEL_CALL_FINISHED="model_call_finished"

@dataclass(frozen=True,slots=True)#frozen表示对象创建后是否运行修改对象
class EventRecord:
    """
    Python 高级语法：@dataclass

    dataclass 自动生成：
    - __init__
    - __repr__
    - __eq__

    frozen=True：
        对象创建后不能修改，避免历史事件被意外篡改。

    slots=True：
        不为每个实例创建 __dict__，节省内存；
        同时禁止随意增加未声明属性。
    """
    event_id: str
    thread_id: str
    sequence:int

    dedupe_key:str | None

    event_type: EventType
    role:str | None
    intent_id:str | None

    content_ref:str
    content_kind:str
    preview:str
    sha256:str

    token_count:int
    metadata:dict[str, Any]#dict为前键后值
    created_at:str

class BlobStore:
    """
    内容寻址存储。

    同一份内容无论被多少个事件引用，只保存一次：

        原始内容
          ↓ SHA-256
        abcdef...
          ↓
        blobs/ab/cdef...
    """

    _REFERENCE_PREFIX="sha256:"#_前缀为命名约定表示类的内部变量，但是不具备实际约束机制
    _DIGEST_PATTERN=re.compile(r"^[0-9a-f]{64}$")

    def __init__(self,root:Path):
        self.root=root
        self.root.mkdir(parents=True,exist_ok=True)#表示创建目录及其父目录且不报错已存在目录

    def put_text(self,content:str)->tuple[str, str]:
        """
        保存文本，返回：

            (content_ref, sha256)

        Python 高级语法：
            tuple[str, str]

        表示返回值是一个包含两个字符串的元组。
        """

        raw=content.encode("utf-8")#sha256要使用二进制数进行编码，所以需要先将raw文字转为utf-8编码
        digest=hashlib.sha256(raw).hexdigest()#hex即将二进制的哈希值转为十六进制
        target=self._digest_path(digest)

        if not target.exists():
            self._atomic_write(target,raw)

        return f"{self._REFERENCE_PREFIX}{digest}",digest#二元组

    def get_text(self,content_ref:str)->str:
        """
        根据引用恢复原始文本。

        读取后重新计算 SHA-256，确认文件没有损坏或被替换。
        """
        digest=self._parse_reference(content_ref)
        path=self._digest_path(digest)

        if not path.exists():
            raise FileNotFoundError(
                f"blob does not exist: {content_ref}"
            )

        raw=path.read_bytes()
        actual_digest=hashlib.sha256(raw).hexdigest()

        if actual_digest!=digest:
            raise IOError(
                f"blob integrity check failed: {content_ref}"
            )
        return raw.decode("utf-8")

    def restore_verified_text(self, content_ref: str, content: str) -> None:
        """Atomically restore known bytes only when they match an existing content identity."""
        digest = self._parse_reference(content_ref)
        raw = content.encode("utf-8")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("restored blob does not match its recorded identity")
        self._atomic_write(self._digest_path(digest), raw)

    def _digest_path(self,digest:str)->Path:
        """
        不把所有 Blob 放在同一个目录。

        前两个字符作为子目录，避免文件数量过多时目录性能下降。
        """
        return self.root / digest[:2] / digest[2:]#引号在哪里就从哪里开始索引，/为运算符重载为目录分隔线

    def _parse_reference(self,content_ref:str)->str:
        if not content_ref.startswith(self._REFERENCE_PREFIX):
            raise ValueError(
                f"unsupported content reference: {content_ref}"
            )#raise为主动抛出异常

        digest=content_ref.removeprefix(
            self._REFERENCE_PREFIX
        )#prefix即前缀，remove即去除前缀

        if not self._DIGEST_PATTERN.fullmatch(digest):#fullmatch全量匹配也要满足正则表达式
            raise ValueError(
                f"invalid content reference: {content_ref}"
            )
        return digest

    def _atomic_write(self,target:Path,raw:bytes)->None:
        """
        原子写入：

        1. 先写临时文件；
        2. flush；
        3. fsync 到磁盘；
        4. os.replace 原子替换目标文件。

        如果进程在写入中途崩溃，不会留下“只有一半内容”的正式文件。
        """
        target.parent.mkdir(parents=True,exist_ok=True)
        fd,temporary_name=tempfile.mkstemp(
            prefix=".pending-",
            dir=target.parent,
        )#返回二元组，文件描述符和临时文件路径

        temporary_path=Path(temporary_name)

        #异常处理结构，try后无论是否发生异常都进行finally内的执行
        try:
            #with，as为python的自动资源管理器，无需实现打开文件，关闭文件等基础操作
            with os.fdopen(fd,"wb") as file:#wb为write binary即二进制写入
                file.write(raw)
                file.flush()
                os.fsync(file.fileno())

            #先进行临时文件的缓冲编写然后通过replace进行覆盖达成原子化编写
            os.replace(temporary_path,target)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

class EventStore:
    """
     Append-only 原始事件日志。

    EventStore 负责：
    - 给每个线程分配严格递增的 sequence；
    - 保存事件元数据；
    - 通过 BlobStore 保存和恢复完整内容；
    - 支持按事件 ID 或序号范围读取历史。
    """
    def __init__(
            self,
            database_path:Path,
            blob_store:BlobStore
    ):
        self.database_path=database_path
        self.blob_store=blob_store
        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )
        self.initialize_database()

    def _connect(self)->sqlite3.Connection:
        """
        每次操作创建独立连接。

        后续并行 Intent 执行时，不应该让多个线程共享同一个
        sqlite3.Connection。
        """
        connection=sqlite3.connect(
            self.database_path,
            timeout=10,
        )
        connection.row_factory=sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    def initialize_database(self)->None:
        schema="""
        CREATE TABLE IF NOT EXISTS event_threads (
            thread_id TEXT PRIMARY KEY,
            next_sequence INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS events (
            event_id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL,
            sequence INTEGER NOT NULL,
            dedupe_key TEXT,

            event_type TEXT NOT NULL,
            role TEXT,
            intent_id TEXT,

            content_ref TEXT NOT NULL,
            content_kind TEXT NOT NULL,
            preview TEXT NOT NULL,
            sha256 TEXT NOT NULL,

            token_count INTEGER NOT NULL DEFAULT 0,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL,

            UNIQUE(thread_id, sequence)
        );

        CREATE INDEX IF NOT EXISTS idx_events_thread_sequence
        ON events(thread_id, sequence);

        CREATE INDEX IF NOT EXISTS idx_events_intent
        ON events(thread_id, intent_id);

        CREATE INDEX IF NOT EXISTS idx_events_type
        ON events(thread_id, event_type);
        """
        with closing(self._connect()) as connection:
            connection.executescript(schema)
            columns={
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(events)"
                )
            }
            if "dedupe_key" not in columns:
                connection.execute(
                    "ALTER TABLE events ADD COLUMN dedupe_key TEXT"
                )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS
                    idx_events_thread_dedupe
                ON events(thread_id, dedupe_key)
                WHERE dedupe_key IS NOT NULL
                """
            )
            connection.commit()

    @contextmanager
    def _write_transaction(self)->Iterator[sqlite3.Connection]:
        """
        Python 高级语法：生成器上下文管理器。

        @contextmanager 会把 yield 前后的代码转换为：

            with self._write_transaction() as connection:
                ...

        yield 前：
            创建事务。

        yield 后：
            提交事务。

        异常时：
            回滚事务。
        """
        connection=self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection#yield为断点，执行到这个位置后中断，还能进行恢复
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def append(
            self,
            *,#表示后面的参数必须通过参数名传参
            thread_id:str,
            event_type:EventType,
            content:Any,#Any为允许任何类型
            dedupe_key:str | None=None,
            role:str | None = None,
            intent_id:str | None = None,
            token_count:int=0,
            metadata:Mapping[str, Any] | None = None,#Mapping表示键值映射
            created_at:str | None = None,
    )->EventRecord:
        """
        追加一个事件。

        Python 高级语法：参数列表中的 *

        * 后面的参数只能使用关键字传递：

            store.append(
                thread_id="thread-1",
                event_type=EventType.USER_MESSAGE,
                content="hello",
            )

        这样可以防止调用方把大量字符串参数顺序写错。
        """
        serialized_content,content_kind=self._serialize_content(content)
        content_ref,digest=self.blob_store.put_text(
            serialized_content,
        )
        normalized_metadata=dict(metadata or {})
        metadata_json=json.dumps(
            normalized_metadata,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            default=str
        )#字符串json化

        timestamp=created_at or self._utc_now()#生成时间戳

        with self._write_transaction() as connection:
            if dedupe_key is not None:
                existing_row=connection.execute(
                    """
                    SELECT *
                    FROM events
                    WHERE thread_id = ?
                      AND dedupe_key = ?
                    """,
                    (thread_id, dedupe_key),
                ).fetchone()
                if existing_row is not None:
                    existing=self._row_to_event(existing_row)
                    if(
                        existing.event_type !=event_type
                        or existing.role != role
                        or existing.intent_id != intent_id
                        or existing.sha256 != digest
                    ):
                        raise ValueError(
                            "dedupe key collision: "
                            f"{thread_id}/{dedupe_key}"
                        )
                    return existing
            sequence=self._allocate_sequence(
                connection,
                thread_id,
            )
            event_id=f"{thread_id}:{sequence}"
            preview=self._make_preview(
                serialized_content
            )
            connection.execute(
                """
                INSERT INTO events (
                    event_id,
                    thread_id,
                    sequence,
                    dedupe_key,
                    event_type,
                    role,
                    intent_id,
                    content_ref,
                    content_kind,
                    preview,
                    sha256,
                    token_count,
                    metadata_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    thread_id,
                    sequence,
                    dedupe_key,
                    event_type.value,
                    role,
                    intent_id,
                    content_ref,
                    content_kind,
                    preview,
                    digest,
                    token_count,
                    metadata_json,
                    timestamp,
                ),
            )

        return EventRecord(
            event_id=event_id,
            thread_id=thread_id,
            sequence=sequence,
            dedupe_key=dedupe_key,
            event_type=event_type,
            role=role,
            intent_id=intent_id,
            content_ref=content_ref,
            content_kind=content_kind,
            preview=preview,
            sha256=digest,
            token_count=token_count,
            metadata=normalized_metadata,
            created_at=timestamp,
        )

    def get_event(
            self,
            event_id:str,
    )->EventRecord | None:
        """
         Python 高级类型：

            EventRecord | None

        表示可能找到事件，也可能返回 None。
        调用方必须显式处理不存在的情况。
        """
        #closing就算保证创建使用完成后能够关闭文件，加上一道保险
        with closing(self._connect()) as connection:
            row=connection.execute(
                """
                SELECT *
                FROM events
                WHERE event_id=?
                """,
                (event_id,),#,代表着二元组
            ).fetchone()
        if row is None:
            return None
        return self._row_to_event(row)

    def get_by_dedupe_key(
            self, *, thread_id: str, dedupe_key: str,
    )->EventRecord | None:
        """按已有唯一索引定位操作，供中断后的幂等重放复用结果。"""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM events WHERE thread_id=? AND dedupe_key=?",
                (thread_id, dedupe_key),
            ).fetchone()
        return None if row is None else self._row_to_event(row)

    def get_latest_event(
            self,
            thread_id:str,
            *,
            event_type:EventType | None=None,
    )->EventRecord | None:
        """
           读取某个线程的最新事件。

           如果传入 event_type，则只读取该类型的最新事件。
        """
        query = """
        SELECT *
        FROM events
        WHERE thread_id = ?
        """
        parameters:list[Any]=[thread_id]

        if event_type is not None:
            query+=" AND event_type = ?"
            parameters.append(event_type.value)

        query+=" ORDER BY sequence DESC LIMIT 1"
        with closing(self._connect()) as connection:
            row=connection.execute(
                query,
                parameters,
            ).fetchone()

        if row is None:
            return None
        return self._row_to_event(row)

    def iter_events(
            self,
            thread_id:str,
            *,
            start_sequence:int=1,
            end_sequence:int | None=None,
    )->Iterator[EventRecord]:
        """
        使用 yield 返回迭代器。

        优点是调用方可以：

            for event in store.iter_events(...):
                ...

        而不需要知道内部如何读取数据。
        """
        query = """
        SELECT *
        FROM events
        WHERE thread_id = ?
          AND sequence >= ?
        """
        parameters:list[Any]=[
            thread_id,
            start_sequence,
        ]
        if end_sequence is not None:
            query += f" AND sequence <= ?"
            parameters.append(end_sequence)
        query += " ORDER BY sequence ASC"

        with closing(self._connect()) as connection:
            rows=connection.execute(
                query,
                parameters,
            ).fetchall()

        for row in rows:
            yield self._row_to_event(row)

    def load_content(
            self,
            event:EventRecord,
    )->Any:
        """
        恢复事件的完整原始内容。

        text 返回 str；
        json 返回原始 dict/list 等 Python 对象。
        """

        serialized=self.blob_store.get_text(
            event.content_ref
        )
        if event.content_kind == "json":
            return json.loads(serialized)#load为dump的反方向即将json转为文本
        return serialized

    def _allocate_sequence(
            self,
            connection:sqlite3.Connection,
            thread_id:str,
    )->int:
        """
        在 BEGIN IMMEDIATE 事务内分配线程序号。
        """
        row=connection.execute(
            """
            SELECT next_sequence
            FROM event_threads
            WHERE thread_id = ?
            """,
            (thread_id,),
        ).fetchone()
        if row is None:
            sequence=1
            connection.execute(
                """
                INSERT INTO event_threads (
                    thread_id,
                    next_sequence
                )
                VALUES (?, ?)
                """,
                (thread_id,2),
            )
            return sequence
        sequence=int(row["next_sequence"])
        connection.execute(
            """
            UPDATE event_threads
            SET next_sequence = ?
            WHERE thread_id = ?
            """,
            (sequence+1,thread_id),
        )
        return sequence

    def _row_to_event(
            self,
            row:sqlite3.Row,
    )->EventRecord:
        return EventRecord(
            event_id=row["event_id"],
            thread_id=row["thread_id"],
            sequence=row["sequence"],
            dedupe_key=row["dedupe_key"],
            event_type=EventType(row["event_type"]),
            role=row["role"],
            intent_id=row["intent_id"],
            content_ref=row["content_ref"],
            content_kind=row["content_kind"],
            preview=row["preview"],
            sha256=row["sha256"],
            token_count=row["token_count"],
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
        )

    @staticmethod
    def _serialize_content(
            content:Any,
    )->tuple[str, str]:
        """
        确定性序列化。

        相同 dict 即使创建顺序不同，只要内容相同，
        sort_keys=True 后也会生成相同文本和 SHA-256。
        """
        if isinstance(content,str):#isinstance为判断对象的类型是否相同
            return content,"text"
        serialized=json.dumps(
            content,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            default=str
        )
        return serialized,"json"

    @staticmethod
    def _make_preview(
            content:str,
            limit:int=300,
    )->str:
        compact=" ".join(content.split())
        if len(compact)<=limit:
            return compact
        return compact[:limit]+"..."

    @staticmethod
    def _utc_now()->str:
        return datetime.now(timezone.utc).isoformat()


