"""
This module contains functions for safely building SQL queries.
Each function returns a composable SQL object (psycopg.sql) and its parameters.
"""

from datetime import datetime
from psycopg import sql
from psycopg.types.json import Jsonb
from typing import Tuple, Any, Optional, List


def build_get_user_by_username_query(username: str) -> Tuple[sql.Composed, Tuple[str]]:
    """
    Builds a SQL query to select a user from the 'users' table by username.

    :param username: The username to search for in the 'users' table.
    :return: A tuple containing the SQL query object and a tuple of parameters for query execution.
    """
    query = sql.SQL("SELECT * FROM {table} WHERE {col_username} = %s").format(
        table=sql.Identifier("users"), col_username=sql.Identifier("username")
    )
    return query, (username,)


def build_add_user_query(
    username: str,
    encrypted_api_key: str,
    date_valid_until: str,
    client: Optional[str] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to insert a new user into the 'users' table.

    :param username: Unique username of the user.
    :param encrypted_api_key: API key already encrypted as string.
    :param date_valid_until: Expiration date in ISO format.
    :param client: Authenticated client to persist at creation time, or
        None when not known (e.g. CLI-created users).
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL(
        "INSERT INTO {table} ({col_username}, {col_api_key}, {col_date}, {col_client}) "
        "VALUES (%s, %s, %s, %s)"
    ).format(
        table=sql.Identifier("users"),
        col_username=sql.Identifier("username"),
        col_api_key=sql.Identifier("api_key"),
        col_date=sql.Identifier("date_valid_until"),
        col_client=sql.Identifier("client"),
    )
    params = (username, encrypted_api_key, date_valid_until, client)
    return query, params


def build_remove_user_query(username: str) -> Tuple[sql.Composed, Tuple[str]]:
    """
    Builds a SQL query to delete a user from the 'users' table by username.

    :param username: The username of the user to remove.
    :return: A tuple with the SQL query and parameters.
    """
    query = sql.SQL("DELETE FROM {table} WHERE {col_username} = %s").format(
        table=sql.Identifier("users"), col_username=sql.Identifier("username")
    )
    return query, (username,)


def build_edit_tokens_query(
    tokens_quantity: int, date_valid_until: str, username: str
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to update a user's token balance and expiration date.

    :param tokens_quantity: Number of tokens to add (can be negative).
    :param date_valid_until: New expiration date (ISO format).
    :param username: The username of the user to update.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "UPDATE {table} "
        "SET {col_tokens} = {col_tokens} + %s, {col_date} = %s "
        "WHERE {col_username} = %s"
    ).format(
        table=sql.Identifier("users"),
        col_tokens=sql.Identifier("tokens"),
        col_date=sql.Identifier("date_valid_until"),
        col_username=sql.Identifier("username"),
    )
    params = (tokens_quantity, date_valid_until, username)
    return query, params


def build_list_users_query(
    limit: int, offset: int = 0, search: Optional[str] = None
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to retrieve users with selected columns from the 'users' table with pagination.

    :param limit: Maximum number of users to retrieve.
    :param offset: Number of users to skip.
    :param search: Optional search term to filter by username.
    :return: Tuple with SQL query and parameters.
    """
    where_clause = sql.SQL("")
    params: List[Any] = []

    if search:
        where_clause = sql.SQL("WHERE {username} ILIKE %s").format(username=sql.Identifier("username"))
        params.append(f"%{search}%")

    params.extend([limit, offset])

    query = sql.SQL(
        "SELECT {id}, {username}, {api_key}, {date_valid_until}, {tokens} FROM {table} {where_clause} ORDER BY {id} ASC LIMIT %s OFFSET %s"
    ).format(
        id=sql.Identifier("id"),
        username=sql.Identifier("username"),
        api_key=sql.Identifier("api_key"),
        date_valid_until=sql.Identifier("date_valid_until"),
        tokens=sql.Identifier("tokens"),
        table=sql.Identifier("users"),
        where_clause=where_clause,
    )
    return query, tuple(params)


def build_get_total_users_count_query(search: Optional[str] = None) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to count total users for pagination.

    :param search: Optional search term to filter by username.
    :return: Tuple with SQL query and parameter tuple.
    """
    where_clause = sql.SQL("")
    params: Tuple[Any, ...] = ()

    if search:
        where_clause = sql.SQL("WHERE {username} ILIKE %s").format(username=sql.Identifier("username"))
        params = (f"%{search}%",)

    query = sql.SQL("SELECT COUNT(*) FROM {table} {where_clause}").format(
        table=sql.Identifier("users"),
        where_clause=where_clause,
    )
    return query, params


def build_check_table_exists_query(
    table_schema: str,
    table_name: str,
) -> Tuple[sql.SQL, Tuple[Any, ...]]:
    """
    Builds a SQL query to check whether a table exists in a given schema.

    :param table_schema: Schema name.
    :param table_name: Table name.
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = %s
          AND table_name = %s
        LIMIT 1
        """
    )
    params = (table_schema, table_name)
    return query, params


def build_check_column_exists_query(
    table_schema: str,
    table_name: str,
    column_name: str,
) -> Tuple[sql.SQL, Tuple[Any, ...]]:
    """
    Builds a SQL query to check whether a column exists on a given table.

    :param table_schema: Schema name.
    :param table_name: Table name.
    :param column_name: Column name.
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL(
        """
        SELECT 1
        FROM information_schema.columns
        WHERE table_schema = %s
          AND table_name = %s
          AND column_name = %s
        LIMIT 1
        """
    )
    params = (table_schema, table_name, column_name)
    return query, params


def build_add_column_query(
    table_schema: str,
    table_name: str,
    column_name: str,
    column_type_sql: sql.SQL,
) -> Tuple[sql.Composed, Tuple[()]]:
    """
    Builds a SQL query to add a new column to an existing table.

    :param table_schema: Schema name.
    :param table_name: Table name.
    :param column_name: Name of the column to add.
    :param column_type_sql: Pre-validated sql.SQL fragment for the column
        type/definition (e.g. sql.SQL("TEXT")). Callers must resolve this
        from a fixed allow-list rather than passing a raw string, so this
        function never builds an unrestricted DDL injection surface.
    :return: Tuple with SQL query and empty parameter tuple.
    """
    query = sql.SQL("ALTER TABLE {table} ADD COLUMN {column} {type}").format(
        table=sql.Identifier(table_schema, table_name),
        column=sql.Identifier(column_name),
        type=column_type_sql,
    )
    return query, ()


def build_check_pgvector_maui_id_exists_query(
    table_name: str,
    maui_id: str,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to check whether a row with the given maui_id
    already exists inside a PGVector namespace table.

    :param table_name: Dynamic PGVector table name.
    :param maui_id: Deterministic Maui paragraph ID.
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL(
        """
        SELECT 1
        FROM {table}
        WHERE langchain_metadata->>'maui_id' = %s
        LIMIT 1
        """
    ).format(
        table=sql.Identifier(table_name),
    )
    params = (maui_id,)
    return query, params


def build_insert_rag_file_query(
    file_id: str,
    file_name: str,
    namespace: str,
    chunk_count: int,
    language: Optional[str],
) -> Tuple[sql.SQL, Tuple[Any, ...]]:
    """
    Builds a SQL query to insert a new record into the rag_files table.

    :param file_id: Unique identifier of the document (file-level, hash-based).
    :param file_name: Original name of the uploaded file.
    :param namespace: Namespace (table) where embeddings are stored.
    :param chunk_count: Number of chunks generated from the document.
    :param language: Language of the document.
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL(
        """
        INSERT INTO rag_files (id, file_name, namespace, chunk_count, language)
        VALUES (%s, %s, %s, %s, %s)
        """
    )
    params = (file_id, file_name, namespace, chunk_count, language)
    return query, params


def build_get_rag_files_page_query(
    limit: int, offset: int
) -> Tuple[sql.SQL, Tuple[int, int]]:
    """
    Builds a SQL query to retrieve one page of the rag_files table, newest
    first. ``id`` breaks ties on ``created_at`` so pages are stable.

    :param limit: Maximum number of rows to return.
    :param offset: Number of rows to skip.
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL(
        "SELECT id, file_name, namespace, chunk_count, language, created_at "
        "FROM rag_files ORDER BY created_at DESC, id ASC "
        "LIMIT %s OFFSET %s"
    )
    return query, (limit, offset)


def build_count_rag_files_query() -> Tuple[sql.SQL, Tuple[()]]:
    """
    Builds a SQL query to count the records in the rag_files table.

    :return: Tuple with SQL query and empty parameter tuple.
    """
    return sql.SQL("SELECT COUNT(*) FROM rag_files"), ()


def build_get_rag_file_for_delete_query(
    file_id: str,
    namespace: str,
) -> Tuple[sql.SQL, Tuple[Any, ...]]:
    """
    Builds a SQL query to lock and validate a RAG file before deletion.

    :param file_id: Unique identifier of the document (file-level, hash-based).
    :param namespace: Normalized namespace where embeddings are stored.
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL(
        "SELECT id FROM rag_files WHERE id = %s AND namespace = %s FOR UPDATE"
    )
    params = (file_id, namespace)
    return query, params


def build_delete_rag_file_query(
    file_id: str,
    namespace: str,
) -> Tuple[sql.SQL, Tuple[Any, ...]]:
    """
    Builds a SQL query to delete a record from the rag_files table by its id
    and normalized namespace.

    :param file_id: Unique identifier of the document (file-level, hash-based).
    :param namespace: Normalized namespace where embeddings are stored.
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL("DELETE FROM rag_files WHERE id = %s AND namespace = %s")
    params = (file_id, namespace)
    return query, params


def build_delete_pgvector_by_file_id_query(
    table_name: str,
    file_id: str,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to delete all chunks of a document from a PGVector
    namespace table, matched by the file_id stored in chunk metadata.

    :param table_name: Dynamic PGVector table name (normalized namespace).
    :param file_id: File-level identifier stored in each chunk's metadata.
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL(
        """
        DELETE FROM {table}
        WHERE langchain_metadata->>'file_id' = %s
        """
    ).format(
        table=sql.Identifier(table_name),
    )
    params = (file_id,)
    return query, params


def build_print_stored_keys_query() -> Tuple[sql.Composed, Tuple[()]]:
    """
    Builds a SQL query to retrieve usernames and encrypted API keys from the 'users' table.

    :return: Tuple with SQL query and empty parameter tuple.
    """
    query = sql.SQL("SELECT {col_user}, {col_key} FROM {table}").format(
        col_user=sql.Identifier("username"),
        col_key=sql.Identifier("api_key"),
        table=sql.Identifier("users"),
    )
    return query, ()


def build_validate_api_key_query(username: str) -> Tuple[sql.Composed, Tuple[str]]:
    """
    Builds a SQL query to retrieve API keys, expiration dates and client for a given user.

    :param username: The username to search for.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "SELECT {col_key}, {col_date}, {col_client} FROM {table} WHERE {col_user} = %s"
    ).format(
        col_key=sql.Identifier("api_key"),
        col_date=sql.Identifier("date_valid_until"),
        col_client=sql.Identifier("client"),
        table=sql.Identifier("users"),
        col_user=sql.Identifier("username"),
    )
    return query, (username,)


def build_get_token_cost_query(
    provider: str, model: str, current_date: str
) -> Tuple[sql.Composed, Tuple[str, str, str, str]]:
    """
    Builds a query to fetch the token prices for a specific provider and model, valid on current_date:
    input, output, cache read and cache write (the last two NULL when not set).

    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "SELECT {in_cost}, {out_cost}, {cache_read_cost}, {cache_write_cost} FROM {table} "
        "WHERE {col_provider} = %s AND {col_model} = %s "
        "AND {col_start} <= %s AND {col_end} >= %s"
    ).format(
        in_cost=sql.Identifier("token_input_cost"),
        out_cost=sql.Identifier("token_output_cost"),
        cache_read_cost=sql.Identifier("token_input_cache_read_cost"),
        cache_write_cost=sql.Identifier("token_input_cache_write_cost"),
        table=sql.Identifier("costs"),
        col_provider=sql.Identifier("provider"),
        col_model=sql.Identifier("model"),
        col_start=sql.Identifier("start_date_valid"),
        col_end=sql.Identifier("end_date_valid"),
    )
    return query, (provider, model, current_date, current_date)


def build_insert_token_log_query(
    date: str,
    user_id: int,
    token_input: int,
    token_output: int,
    cost: float,
    model: str,
    provider: str,
    service: str,
    request_id: str,
    source: Optional[str],
    embedding_operation_kind: Optional[str] = None,
    quantity_origin: Optional[str] = None,
    cost_origin: Optional[str] = None,
    token_input_cache_read: Optional[int] = None,
    token_input_cache_write: Optional[int] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to insert a new usage log into the 'logs' table
    and returns the generated log ID.

    The three provenance values are optional and additive: a caller that
    omits them writes SQL NULL, which is what an LLM or ASR row means. This
    builder does not validate them; the vocabulary is owned above the
    database boundary.

    The two prompt-cache counts are the part of token_input read from and
    written to the provider's cache; NULL means "not reported".

    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "INSERT INTO {table} ({col_date}, {col_user}, {col_in}, {col_out}, {col_cost}, {col_model}, {col_provider}, {col_service}, {col_request_id}, {col_source}, {col_op_kind}, {col_quantity_origin}, {col_cost_origin}, {col_cache_read}, {col_cache_write}) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
        "RETURNING id"
    ).format(
        table=sql.Identifier("logs"),
        col_date=sql.Identifier("date"),
        col_user=sql.Identifier("user_id"),
        col_in=sql.Identifier("token_input"),
        col_out=sql.Identifier("token_output"),
        col_cost=sql.Identifier("cost"),
        col_model=sql.Identifier("model"),
        col_provider=sql.Identifier("provider"),
        col_service=sql.Identifier("service"),
        col_request_id=sql.Identifier("request_id"),
        col_source=sql.Identifier("source"),
        col_op_kind=sql.Identifier("embedding_operation_kind"),
        col_quantity_origin=sql.Identifier("quantity_origin"),
        col_cost_origin=sql.Identifier("cost_origin"),
        col_cache_read=sql.Identifier("token_input_cache_read"),
        col_cache_write=sql.Identifier("token_input_cache_write"),
    )
    params = (
        date,
        user_id,
        token_input,
        token_output,
        cost,
        model,
        provider,
        service,
        request_id,
        source,
        embedding_operation_kind,
        quantity_origin,
        cost_origin,
        token_input_cache_read,
        token_input_cache_write,
    )
    return query, params


def build_get_total_users_query() -> Tuple[sql.Composed, Tuple[()]]:
    """
    Builds a SQL query to count the total number of users.

    :return: Tuple with SQL query and empty parameter tuple.
    """
    query = sql.SQL("SELECT COUNT(*) FROM {table}").format(
        table=sql.Identifier("users")
    )
    return query, ()


def build_get_total_tokens_query() -> Tuple[sql.Composed, Tuple[()]]:
    """
    Builds a SQL query to sum the total number of tokens for all users.

    :return: Tuple with SQL query and empty parameter tuple.
    """
    query = sql.SQL("SELECT SUM({tokens}) FROM {table}").format(
        tokens=sql.Identifier("tokens"), table=sql.Identifier("users")
    )
    return query, ()


# Columns of the logs table the Usage admin page can filter on by exact
# value. Keys are trusted identifiers (never user input) and are inlined as
# SQL; the values are always bound as parameters.
LOG_FILTER_COLUMNS: Tuple[str, ...] = ("service", "source", "model", "provider")


def build_logs_filter_clause(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    filters: Optional[dict] = None,
) -> Tuple[sql.Composable, List[Any]]:
    """
    Builds the WHERE clause shared by every Usage admin query, so the table,
    its count, the stats cards, the daily chart and Top Users always describe
    the same rows. Queries using it alias logs as ``l`` and LEFT JOIN users as
    ``u``.

    :param start_date: Start date string (YYYY-MM-DD); used with end_date.
    :param end_date: End date string (YYYY-MM-DD), inclusive.
    :param search: Free-text term matched against username, model, provider.
    :param filters: Exact-match filters: ``user_id`` (int) and any key of
        LOG_FILTER_COLUMNS. Empty values are ignored.
    :return: Tuple with the clause (empty when unfiltered) and its parameters.
    """
    conditions: List[sql.Composable] = []
    params: List[Any] = []

    if start_date and end_date:
        conditions.append(
            sql.SQL(
                "l.date::timestamp >= %s::timestamp AND l.date::timestamp <= %s::timestamp"
            )
        )
        params.extend([start_date, end_date + " 23:59:59"])

    if search:
        conditions.append(
            sql.SQL("(u.username ILIKE %s OR l.model ILIKE %s OR l.provider ILIKE %s)")
        )
        params.extend([f"%{search}%", f"%{search}%", f"%{search}%"])

    filters = filters or {}
    if filters.get("user_id") is not None:
        conditions.append(sql.SQL("l.user_id = %s"))
        params.append(filters["user_id"])
    for column in LOG_FILTER_COLUMNS:
        value = filters.get(column)
        if value:
            conditions.append(sql.SQL("l." + column + " = %s"))
            params.append(value)

    if not conditions:
        return sql.SQL(""), params
    return sql.SQL("WHERE ") + sql.SQL(" AND ").join(conditions), params


def build_get_logs_for_admin_query(
    limit: int,
    offset: int = 0,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    filters: Optional[dict] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to retrieve one page of logs for the admin panel.

    :param limit: Maximum number of logs to retrieve.
    :param offset: Number of logs to skip.
    :param start_date: Start date string (YYYY-MM-DD).
    :param end_date: End date string (YYYY-MM-DD).
    :param search: Optional search term to filter by username, model, or provider.
    :param filters: Optional exact-match filters (see build_logs_filter_clause).
    :return: Tuple with SQL query and parameters.
    """
    where_clause, params = build_logs_filter_clause(
        start_date, end_date, search, filters
    )
    params.extend([limit, offset])

    query = sql.SQL(
        """
        SELECT l.id, l.user_id, u.username, l.date, l.token_input,
               l.token_output, l.cost, l.model, l.provider, l.service,
               l.request_id, l.duration_ms, l.source,
               l.token_input_cache_read, l.token_input_cache_write
        FROM {logs} l
        LEFT JOIN {users} u ON l.user_id = u.id
        {where_clause}
        ORDER BY l.date DESC, l.id DESC
        LIMIT %s OFFSET %s
    """
    ).format(
        logs=sql.Identifier("logs"),
        users=sql.Identifier("users"),
        where_clause=where_clause,
    )
    return query, tuple(params)


def build_get_total_logs_count_query(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    filters: Optional[dict] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to count the logs matching the admin filters.

    :param start_date: Start date string (YYYY-MM-DD).
    :param end_date: End date string (YYYY-MM-DD).
    :param search: Optional search term to filter by username, model, or provider.
    :param filters: Optional exact-match filters (see build_logs_filter_clause).
    :return: Tuple with SQL query and parameter tuple.
    """
    where_clause, params = build_logs_filter_clause(
        start_date, end_date, search, filters
    )
    query = sql.SQL(
        "SELECT COUNT(*) FROM {logs} l LEFT JOIN {users} u ON l.user_id = u.id {where_clause}"
    ).format(
        logs=sql.Identifier("logs"),
        users=sql.Identifier("users"),
        where_clause=where_clause,
    )
    return query, tuple(params)


def build_get_log_filter_values_query(
    column: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query listing the distinct non-empty values of one filterable
    logs column within the date range, for the admin filter dropdowns.

    :param column: One of LOG_FILTER_COLUMNS.
    :param start_date: Start date string (YYYY-MM-DD).
    :param end_date: End date string (YYYY-MM-DD).
    :return: Tuple with SQL query and parameter tuple.
    :raises ValueError: when column is not filterable.
    """
    if column not in LOG_FILTER_COLUMNS:
        raise ValueError(f"Unsupported logs filter column: {column}")
    where_clause, params = build_logs_filter_clause(start_date, end_date)
    not_empty = sql.SQL("l." + column + " IS NOT NULL AND l." + column + " <> ''")
    where_clause = (
        where_clause + sql.SQL(" AND ") + not_empty
        if params
        else sql.SQL("WHERE ") + not_empty
    )
    query = sql.SQL(
        "SELECT DISTINCT {col} FROM {logs} l {where_clause} ORDER BY 1"
    ).format(
        col=sql.SQL("l." + column),
        logs=sql.Identifier("logs"),
        where_clause=where_clause,
    )
    return query, tuple(params)


def build_get_log_filter_users_query(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query listing the users with logs in the date range, for the
    admin user filter dropdown.

    :param start_date: Start date string (YYYY-MM-DD).
    :param end_date: End date string (YYYY-MM-DD).
    :return: Tuple with SQL query and parameter tuple (rows: id, username).
    """
    where_clause, params = build_logs_filter_clause(start_date, end_date)
    query = sql.SQL(
        """
        SELECT DISTINCT u.id, u.username
        FROM {logs} l
        JOIN {users} u ON l.user_id = u.id
        {where_clause}
        ORDER BY u.username
    """
    ).format(
        logs=sql.Identifier("logs"),
        users=sql.Identifier("users"),
        where_clause=where_clause,
    )
    return query, tuple(params)


def build_update_user_tokens_query(
    user_id: int, new_tokens: int, date_valid_until: Any
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to update the tokens and expiration date for a user.

    :param user_id: ID of the user to update.
    :param new_tokens: New token value.
    :param date_valid_until: New expiration date.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "UPDATE {table} SET {tokens} = %s, {date_valid_until} = %s WHERE {id} = %s"
    ).format(
        table=sql.Identifier("users"),
        tokens=sql.Identifier("tokens"),
        date_valid_until=sql.Identifier("date_valid_until"),
        id=sql.Identifier("id"),
    )
    return query, (new_tokens, date_valid_until, user_id)


def build_update_usage_duration_query(
    log_id: int, duration_ms: int
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to update the duration_ms of a logs row.

    :param log_id: ID of the log row to update.
    :param duration_ms: New duration value, in milliseconds.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL("UPDATE {table} SET {duration_ms} = %s WHERE {id} = %s").format(
        table=sql.Identifier("logs"),
        duration_ms=sql.Identifier("duration_ms"),
        id=sql.Identifier("id"),
    )
    return query, (duration_ms, log_id)


def build_set_user_client_if_missing_query(
    username: str, client: str
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to set a user's client only if it is not already set.

    The fill-if-empty invariant is enforced by the WHERE clause itself
    (client IS NULL), so the row is only updated when no client has been
    persisted yet - no application-side read/decide/write ownership check.

    :param username: The username of the user to update.
    :param client: Candidate client value to persist.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "UPDATE {table} SET {client} = %s WHERE {username} = %s AND {client} IS NULL"
    ).format(
        table=sql.Identifier("users"),
        client=sql.Identifier("client"),
        username=sql.Identifier("username"),
    )
    return query, (client, username)


def build_get_total_log_stats_query(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    filters: Optional[dict] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to get total log statistics for the admin filters.

    :param start_date: Start date string (YYYY-MM-DD).
    :param end_date: End date string (YYYY-MM-DD).
    :param search: Optional search term to filter by username, model, or provider.
    :param filters: Optional exact-match filters (see build_logs_filter_clause).
    :return: Tuple with SQL query and parameter tuple.
    """
    where_clause, params = build_logs_filter_clause(
        start_date, end_date, search, filters
    )
    query = sql.SQL(
        """
        SELECT
            COALESCE(SUM(l.token_input), 0) as total_input,
            COALESCE(SUM(l.token_output), 0) as total_output,
            COALESCE(SUM(l.cost), 0.0) as total_cost,
            COUNT(*) as total_requests
        FROM {logs} l
        LEFT JOIN {users} u ON l.user_id = u.id
        {where_clause}
    """
    ).format(
        logs=sql.Identifier("logs"),
        users=sql.Identifier("users"),
        where_clause=where_clause,
    )
    return query, tuple(params)


def build_get_daily_log_stats_query(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    filters: Optional[dict] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to get daily log statistics for the admin filters.
    If no dates are provided, defaults to the last 7 days.

    :param start_date: Start date string (YYYY-MM-DD).
    :param end_date: End date string (YYYY-MM-DD).
    :param search: Optional search term to filter by username, model, or provider.
    :param filters: Optional exact-match filters (see build_logs_filter_clause).
    :return: Tuple with SQL query and parameter tuple.
    """
    where_clause, params = build_logs_filter_clause(
        start_date, end_date, search, filters
    )
    if not (start_date and end_date):
        default_range = sql.SQL("l.date::timestamp >= CURRENT_DATE - INTERVAL '7 days'")
        where_clause = (
            where_clause + sql.SQL(" AND ") + default_range
            if params
            else sql.SQL("WHERE ") + default_range
        )

    query = sql.SQL(
        """
        SELECT
            DATE(l.date::timestamp) as day,
            SUM(l.token_input) as input_tokens,
            SUM(l.token_output) as output_tokens
        FROM {logs} l
        LEFT JOIN {users} u ON l.user_id = u.id
        {where_clause}
        GROUP BY DATE(l.date::timestamp)
        ORDER BY day
    """
    ).format(
        logs=sql.Identifier("logs"),
        users=sql.Identifier("users"),
        where_clause=where_clause,
    )
    return query, tuple(params)


def build_get_top_users_by_token_usage_query(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    filters: Optional[dict] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to get the top 5 users by token usage for the admin
    filters.

    :param start_date: Start date string (YYYY-MM-DD).
    :param end_date: End date string (YYYY-MM-DD).
    :param search: Optional search term to filter by username, model, or provider.
    :param filters: Optional exact-match filters (see build_logs_filter_clause).
    :return: Tuple with SQL query and parameter tuple.
    """
    where_clause, params = build_logs_filter_clause(
        start_date, end_date, search, filters
    )
    query = sql.SQL(
        """
        SELECT
            u.username,
            SUM(l.token_input + l.token_output) as total_tokens
        FROM {logs} l
        LEFT JOIN {users} u ON l.user_id = u.id
        {where_clause}
        GROUP BY u.username
        ORDER BY total_tokens DESC
        LIMIT 5
    """
    ).format(
        logs=sql.Identifier("logs"),
        users=sql.Identifier("users"),
        where_clause=where_clause,
    )
    return query, tuple(params)


def build_get_user_by_id_query(user_id: int) -> Tuple[sql.Composed, Tuple[int]]:
    """
    Builds a SQL query to retrieve a user by their ID.

    :param user_id: The ID of the user to retrieve.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "SELECT {id}, {username}, {api_key}, {date_valid_until}, {tokens} FROM {table} WHERE {id} = %s"
    ).format(
        id=sql.Identifier("id"),
        username=sql.Identifier("username"),
        api_key=sql.Identifier("api_key"),
        date_valid_until=sql.Identifier("date_valid_until"),
        tokens=sql.Identifier("tokens"),
        table=sql.Identifier("users"),
    )
    return query, (user_id,)


def build_get_prompt_query(
    title: str, version: Optional[int] = None
) -> Tuple[sql.Composed, Tuple[str, int] | Tuple[str]]:
    """
    Builds a SQL query to retrieve a prompt by title, optionally filtering by version.
    If version is None, returns the prompt with the highest version for that title.

    :param title: The identifier of the prompt (e.g., 'start_chat_system').
    :param version: Optional specific version to retrieve.
    :return: Tuple of SQL query and parameters.
    """
    if version is not None:
        query = sql.SQL(
            "SELECT {col_message} FROM {table} "
            "WHERE {col_title} = %s AND {col_version} = %s"
        ).format(
            col_message=sql.Identifier("message"),
            table=sql.Identifier("prompts"),
            col_title=sql.Identifier("title"),
            col_version=sql.Identifier("version"),
        )
        return query, (title, version)
    else:
        query = sql.SQL(
            "SELECT {col_message} FROM {table} "
            "WHERE {col_title} = %s "
            "ORDER BY {col_version} DESC LIMIT 1"
        ).format(
            col_message=sql.Identifier("message"),
            table=sql.Identifier("prompts"),
            col_title=sql.Identifier("title"),
            col_version=sql.Identifier("version"),
        )
        return query, (title,)


def build_get_all_prompts_query() -> Tuple[sql.Composed, Tuple[()]]:
    """
    Builds a SQL query to retrieve all prompts.

    :return: Tuple with SQL query and empty parameter tuple.
    """
    query = sql.SQL(
        "SELECT {id}, {title}, {version}, {message} FROM {table} ORDER BY {id} ASC"
    ).format(
        id=sql.Identifier("id"),
        title=sql.Identifier("title"),
        version=sql.Identifier("version"),
        message=sql.Identifier("message"),
        table=sql.Identifier("prompts"),
    )
    return query, ()


def build_get_prompt_by_id_query(prompt_id: int) -> Tuple[sql.Composed, Tuple[int]]:
    """
    Builds a SQL query to retrieve a prompt by its ID.

    :param prompt_id: The ID of the prompt to retrieve.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "SELECT {id}, {title}, {version}, {message} FROM {table} WHERE {id} = %s"
    ).format(
        id=sql.Identifier("id"),
        title=sql.Identifier("title"),
        version=sql.Identifier("version"),
        message=sql.Identifier("message"),
        table=sql.Identifier("prompts"),
    )
    return query, (prompt_id,)


def build_add_prompt_query(
    title: str, version: int, message: str
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to insert a new prompt into the 'prompts' table.

    :param title: Title of the prompt.
    :param version: Version of the prompt.
    :param message: Message of the prompt.
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL(
        "INSERT INTO {table} ({col_title}, {col_version}, {col_message}) "
        "VALUES (%s, %s, %s)"
    ).format(
        table=sql.Identifier("prompts"),
        col_title=sql.Identifier("title"),
        col_version=sql.Identifier("version"),
        col_message=sql.Identifier("message"),
    )
    params = (title, version, message)
    return query, params


def build_update_prompt_query(
    prompt_id: int, title: str, version: int, message: str
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to update a prompt.

    :param prompt_id: ID of the prompt to update.
    :param title: New title value.
    :param version: New version value.
    :param message: New message value.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "UPDATE {table} SET {title} = %s, {version} = %s, {message} = %s WHERE {id} = %s"
    ).format(
        table=sql.Identifier("prompts"),
        title=sql.Identifier("title"),
        version=sql.Identifier("version"),
        message=sql.Identifier("message"),
        id=sql.Identifier("id"),
    )
    return query, (title, version, message, prompt_id)


def build_delete_prompt_query(prompt_id: int) -> Tuple[sql.Composed, Tuple[int]]:
    """
    Builds a SQL query to delete a prompt from the 'prompts' table by prompt_id.

    :param prompt_id: The id of the prompt to remove.
    :return: A tuple with the SQL query and parameters.
    """
    query = sql.SQL("DELETE FROM {table} WHERE {col_id} = %s").format(
        table=sql.Identifier("prompts"), col_id=sql.Identifier("id")
    )
    return query, (prompt_id,)


def build_add_cost_query(
    model: str,
    provider: str,
    token_input_cost: float,
    token_output_cost: float,
    start_date_valid: str,
    end_date_valid: str,
    token_input_cache_read_cost: Optional[float] = None,
    token_input_cache_write_cost: Optional[float] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to insert a new cost entry into the 'costs' table.

    :param model: Model name.
    :param provider: Provider name.
    :param token_input_cost: Cost per input token.
    :param token_output_cost: Cost per output token.
    :param start_date_valid: Start date of validity.
    :param end_date_valid: End date of validity.
    :param token_input_cache_read_cost: Cost per input token read from the prompt
        cache; None (NULL) prices them as normal input tokens.
    :param token_input_cache_write_cost: Cost per input token written to the prompt
        cache; None (NULL) prices them as normal input tokens.
    :return: Tuple with SQL query and parameters.
    """
    query = sql.SQL(
        "INSERT INTO {table} ({col_model}, {col_provider}, {col_in_cost}, {col_out_cost}, {col_start}, {col_end}, "
        "{col_cache_read_cost}, {col_cache_write_cost}) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
    ).format(
        table=sql.Identifier("costs"),
        col_model=sql.Identifier("model"),
        col_provider=sql.Identifier("provider"),
        col_in_cost=sql.Identifier("token_input_cost"),
        col_out_cost=sql.Identifier("token_output_cost"),
        col_start=sql.Identifier("start_date_valid"),
        col_end=sql.Identifier("end_date_valid"),
        col_cache_read_cost=sql.Identifier("token_input_cache_read_cost"),
        col_cache_write_cost=sql.Identifier("token_input_cache_write_cost"),
    )
    params = (
        model,
        provider,
        token_input_cost,
        token_output_cost,
        start_date_valid,
        end_date_valid,
        token_input_cache_read_cost,
        token_input_cache_write_cost,
    )
    return query, params


def build_update_cost_query(
    cost_id: int,
    model: str,
    provider: str,
    token_input_cost: float,
    token_output_cost: float,
    start_date_valid: str,
    end_date_valid: str,
    token_input_cache_read_cost: Optional[float] = None,
    token_input_cache_write_cost: Optional[float] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to update a cost entry.

    :param cost_id: ID of the cost entry to update.
    :param model: New model name.
    :param provider: New provider name.
    :param token_input_cost: New input token cost.
    :param token_output_cost: New output token cost.
    :param start_date_valid: New start date.
    :param end_date_valid: New end date.
    :param token_input_cache_read_cost: New cache-read input token cost, or None.
    :param token_input_cache_write_cost: New cache-write input token cost, or None.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "UPDATE {table} SET {col_model} = %s, {col_provider} = %s, "
        "{col_in_cost} = %s, {col_out_cost} = %s, "
        "{col_start} = %s, {col_end} = %s, "
        "{col_cache_read_cost} = %s, {col_cache_write_cost} = %s "
        "WHERE {col_id} = %s"
    ).format(
        table=sql.Identifier("costs"),
        col_model=sql.Identifier("model"),
        col_provider=sql.Identifier("provider"),
        col_in_cost=sql.Identifier("token_input_cost"),
        col_out_cost=sql.Identifier("token_output_cost"),
        col_start=sql.Identifier("start_date_valid"),
        col_end=sql.Identifier("end_date_valid"),
        col_cache_read_cost=sql.Identifier("token_input_cache_read_cost"),
        col_cache_write_cost=sql.Identifier("token_input_cache_write_cost"),
        col_id=sql.Identifier("id"),
    )
    params = (
        model,
        provider,
        token_input_cost,
        token_output_cost,
        start_date_valid,
        end_date_valid,
        token_input_cache_read_cost,
        token_input_cache_write_cost,
        cost_id,
    )
    return query, params


def build_delete_cost_query(cost_id: int) -> Tuple[sql.Composed, Tuple[int]]:
    """
    Builds a SQL query to delete a cost entry from the 'costs' table by id.

    :param cost_id: The id of the cost entry to remove.
    :return: A tuple with the SQL query and parameters.
    """
    query = sql.SQL("DELETE FROM {table} WHERE {col_id} = %s").format(
        table=sql.Identifier("costs"), col_id=sql.Identifier("id")
    )
    return query, (cost_id,)


def build_get_all_costs_query() -> Tuple[sql.Composed, Tuple[()]]:
    """
    Builds a SQL query to retrieve all cost entries.

    :return: Tuple with SQL query and empty parameter tuple.
    """
    query = sql.SQL(
        "SELECT {id}, {model}, {provider}, {in_cost}, {out_cost}, {start}, {end}, "
        "{cache_read_cost}, {cache_write_cost} "
        "FROM {table} ORDER BY {id} ASC"
    ).format(
        id=sql.Identifier("id"),
        model=sql.Identifier("model"),
        provider=sql.Identifier("provider"),
        in_cost=sql.Identifier("token_input_cost"),
        out_cost=sql.Identifier("token_output_cost"),
        start=sql.Identifier("start_date_valid"),
        end=sql.Identifier("end_date_valid"),
        cache_read_cost=sql.Identifier("token_input_cache_read_cost"),
        cache_write_cost=sql.Identifier("token_input_cache_write_cost"),
        table=sql.Identifier("costs"),
    )
    return query, ()


def build_get_cost_by_id_query(cost_id: int) -> Tuple[sql.Composed, Tuple[int]]:
    """
    Builds a SQL query to retrieve a cost entry by its ID.

    :param cost_id: The ID of the cost entry to retrieve.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "SELECT {id}, {model}, {provider}, {in_cost}, {out_cost}, {start}, {end}, "
        "{cache_read_cost}, {cache_write_cost} "
        "FROM {table} WHERE {id} = %s"
    ).format(
        id=sql.Identifier("id"),
        model=sql.Identifier("model"),
        provider=sql.Identifier("provider"),
        in_cost=sql.Identifier("token_input_cost"),
        out_cost=sql.Identifier("token_output_cost"),
        start=sql.Identifier("start_date_valid"),
        end=sql.Identifier("end_date_valid"),
        cache_read_cost=sql.Identifier("token_input_cache_read_cost"),
        cache_write_cost=sql.Identifier("token_input_cache_write_cost"),
        table=sql.Identifier("costs"),
    )
    return query, (cost_id,)


def build_get_daily_stats_query(date: str) -> Tuple[sql.Composed, Tuple[str]]:
    """
    Builds a SQL query to get total tokens and cost for a specific date.

    :param date: Date string in YYYY-MM-DD format.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        """
        SELECT
            COALESCE(SUM({token_input} + {token_output}), 0) as total_tokens,
            COALESCE(SUM({cost}), 0.0) as total_cost
        FROM {table}
        WHERE DATE({col_date}) = %s
    """
    ).format(
        token_input=sql.Identifier("token_input"),
        token_output=sql.Identifier("token_output"),
        cost=sql.Identifier("cost"),
        table=sql.Identifier("logs"),
        col_date=sql.Identifier("date"),
    )
    return query, (date,)


def build_get_recent_activity_query() -> Tuple[sql.Composed, Tuple[()]]:
    """
    Builds a SQL query to get the 3 most recent activities (logs and new users).
    Derives user creation date from date_valid_until (assuming 1 year validity).

    :return: Tuple of SQL query and empty parameters.
    """
    query = sql.SQL(
        """
        SELECT type, date, details FROM (
            SELECT 
                'log' as type, 
                {log_date}::timestamp as date, 
                'New Log: ' || {model} as details
            FROM {logs_table}
            
            UNION ALL
            
            SELECT 
                'user' as type, 
                ({user_date}::date - INTERVAL '1 year')::timestamp as date, 
                'New User: ' || {username} as details
            FROM {users_table}
        ) as combined_activity
        ORDER BY date DESC
        LIMIT 3
    """
    ).format(
        log_date=sql.Identifier("date"),
        model=sql.Identifier("model"),
        logs_table=sql.Identifier("logs"),
        user_date=sql.Identifier("date_valid_until"),
        username=sql.Identifier("username"),
        users_table=sql.Identifier("users"),
    )
    return query, ()


def build_insert_feedback_query(
    user_email: str,
    question: str,
    answer: str,
    feedback_value: str,
    log_id: Optional[int] = None,
    source: Optional[str] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to insert a new feedback entry.

    :param user_email: Username (email) of the user submitting the feedback.
    :param question: The question being evaluated.
    :param answer: The answer being evaluated.
    :param feedback_value: Feedback value ('positive' or 'negative').
    :param log_id: Optional reference to logs.id.
    :param source: Optional source identifier (e.g. 'agentchat', 'completion').
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "INSERT INTO {table} "
        "({col_user}, {col_question}, {col_answer}, {col_feedback}, {col_log}, {col_source}) "
        "VALUES (%s, %s, %s, %s, %s, %s) "
        "RETURNING {col_id}"
    ).format(
        table=sql.Identifier("feedback"),
        col_user=sql.Identifier("user_email"),
        col_question=sql.Identifier("question"),
        col_answer=sql.Identifier("answer"),
        col_feedback=sql.Identifier("feedback_value"),
        col_log=sql.Identifier("log_id"),
        col_source=sql.Identifier("source"),
        col_id=sql.Identifier("id"),
    )

    params = (
        user_email,
        question,
        answer,
        feedback_value,
        log_id,
        source,
    )

    return query, params


def build_get_feedback_for_admin_query(
    limit: int,
    offset: int = 0,
    source_filter: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to retrieve feedback entries for the admin panel with pagination.

    :param limit: Maximum number of entries.
    :param offset: Offset number.
    :param source_filter: Optional source to filter by.
    :param start_date: Start date string (YYYY-MM-DD).
    :param end_date: End date string (YYYY-MM-DD).
    :return: Tuple of SQL query and parameters.
    """
    base_query = """
        SELECT f.id, f.user_email, f.question, f.answer, f.feedback_value, f.timestamp, f.log_id, f.source, l.model
        FROM {table} f
        LEFT JOIN {logs_table} l ON f.log_id = l.id
    """

    conditions = []
    params: List[Any] = []

    if source_filter:
        conditions.append("f.{col_source} = %s")
        params.append(source_filter)

    if start_date and end_date:
        conditions.append(
            "f.timestamp::timestamp >= %s::timestamp AND f.timestamp::timestamp <= %s::timestamp"
        )
        params.append(start_date)
        params.append(end_date + " 23:59:59")

    if conditions:
        base_query += " WHERE " + " AND ".join(conditions)

    base_query += " ORDER BY f.timestamp DESC LIMIT %s OFFSET %s"
    params.extend([limit, offset])

    query = sql.SQL(base_query).format(
        table=sql.Identifier("feedback"),
        logs_table=sql.Identifier("logs"),
        col_source=sql.Identifier("source"),
    )

    return query, tuple(params)


def build_get_total_feedback_count_query(
    source_filter: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to count total feedback entries.
    """
    base_query = "SELECT COUNT(*) FROM {table} f"

    conditions = []
    params: List[Any] = []

    if source_filter:
        conditions.append("f.{col_source} = %s")
        params.append(source_filter)

    if start_date and end_date:
        conditions.append(
            "f.timestamp::timestamp >= %s::timestamp AND f.timestamp::timestamp <= %s::timestamp"
        )
        params.append(start_date)
        params.append(end_date + " 23:59:59")

    if conditions:
        base_query += " WHERE " + " AND ".join(conditions)

    query = sql.SQL(base_query).format(
        table=sql.Identifier("feedback"), col_source=sql.Identifier("source")
    )

    return query, tuple(params)


def build_get_feedback_stats_query(
    source_filter: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to retrieve feedback statistics.

    :param source_filter: Optional source to filter by.
    :return: Tuple of SQL query and parameters.
    """

    where_clause = sql.SQL("")
    conditions = []
    params: List[Any] = []

    if source_filter:
        conditions.append(
            sql.SQL("{col_source} = %s").format(col_source=sql.Identifier("source"))
        )
        params.append(source_filter)

    if start_date and end_date:
        conditions.append(
            sql.SQL(
                "timestamp::timestamp >= %s::timestamp AND timestamp::timestamp <= %s::timestamp"
            )
        )
        params.append(start_date)
        params.append(end_date + " 23:59:59")

    if conditions:
        where_clause = sql.SQL("WHERE ") + sql.SQL(" AND ").join(conditions)

    query = sql.SQL(
        """
        SELECT 
            COUNT(*) as total,
            COUNT(*) FILTER (WHERE {col_feedback} = 'positive') as positive_count,
            COUNT(*) FILTER (WHERE {col_feedback} = 'negative') as negative_count
        FROM {table}
        {where_clause}
    """
    ).format(
        table=sql.Identifier("feedback"),
        col_feedback=sql.Identifier("feedback_value"),
        where_clause=where_clause,
    )

    return query, tuple(params)


def build_get_feedback_sources_query() -> Tuple[sql.Composed, Tuple[()]]:
    """
    Builds a SQL query to retrieve distinct feedback sources.

    :return: Tuple of SQL query and empty parameters.
    """
    query = sql.SQL(
        """
        SELECT DISTINCT {col_source} FROM {table} WHERE {col_source} IS NOT NULL ORDER BY {col_source}
    """
    ).format(table=sql.Identifier("feedback"), col_source=sql.Identifier("source"))
    return query, ()


def build_get_feedback_model_stats_query(
    source_filter: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to retrieve feedback counts grouped by model.
    """
    base_query = """
        SELECT l.model, COUNT(f.id) as count
        FROM {table} f
        LEFT JOIN {logs_table} l ON f.log_id = l.id
    """

    conditions = []
    params: List[Any] = []

    if source_filter:
        conditions.append("f.{col_source} = %s")
        params.append(source_filter)

    if start_date and end_date:
        conditions.append(
            "f.timestamp::timestamp >= %s::timestamp AND f.timestamp::timestamp <= %s::timestamp"
        )
        params.append(start_date)
        params.append(end_date + " 23:59:59")

    if conditions:
        base_query += " WHERE " + " AND ".join(conditions)

    base_query += " GROUP BY l.model ORDER BY count DESC"

    query = sql.SQL(base_query).format(
        table=sql.Identifier("feedback"),
        logs_table=sql.Identifier("logs"),
        col_source=sql.Identifier("source"),
    )

    return query, tuple(params)


def build_insert_operational_event_query(
    event_time: Any,
    level: str,
    logger_name: str,
    event: str,
    request_id: Optional[str],
    app_id: Optional[str],
    provider: Optional[str],
    model: Optional[str],
    duration_ms: Optional[int],
    error_type: Optional[str],
    details_json: Optional[str],
    message: Optional[str],
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to insert one Operational event row into the
    'operational_events' table.

    details_json is passed as TEXT and cast with %s::jsonb; when None,
    PostgreSQL receives NULL.

    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "INSERT INTO {table} "
        "({col_event_time}, {col_level}, {col_logger}, {col_event}, "
        "{col_request_id}, {col_app_id}, {col_provider}, {col_model}, "
        "{col_duration_ms}, {col_error_type}, {col_details}, {col_message}) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)"
    ).format(
        table=sql.Identifier("operational_events"),
        col_event_time=sql.Identifier("event_time"),
        col_level=sql.Identifier("level"),
        col_logger=sql.Identifier("logger"),
        col_event=sql.Identifier("event"),
        col_request_id=sql.Identifier("request_id"),
        col_app_id=sql.Identifier("app_id"),
        col_provider=sql.Identifier("provider"),
        col_model=sql.Identifier("model"),
        col_duration_ms=sql.Identifier("duration_ms"),
        col_error_type=sql.Identifier("error_type"),
        col_details=sql.Identifier("details"),
        col_message=sql.Identifier("message"),
    )
    params = (
        event_time,
        level,
        logger_name,
        event,
        request_id,
        app_id,
        provider,
        model,
        duration_ms,
        error_type,
        details_json,
        message,
    )
    return query, params

# ---------------------------------------------------------------------------
# Analysis briefs
# ---------------------------------------------------------------------------

_ANALYSIS_BRIEF_COLUMNS = (
    "id",
    "user_email",
    "name",
    "brief",
    "prompt_text",
    "transcript",
    "model",
    "provider",
    "status",
    "approved_at",
    "created_at",
)


def build_insert_analysis_brief_query(
    user_email: str,
    name: str,
    brief: dict,
    prompt_text: str,
    transcript: Optional[list],
    model: Optional[str],
    provider: Optional[str],
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to insert a user-approved analysis brief.

    :param user_email: Username (email) of the user who approved the brief.
    :param name: Human-readable brief name.
    :param brief: The structured brief (stored as JSONB).
    :param prompt_text: The rendered prompt for the data analyst.
    :param transcript: The interview transcript (stored as JSONB), if any.
    :param model: Model that conducted the interview.
    :param provider: Provider of that model.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "INSERT INTO {table} "
        "({col_user}, {col_name}, {col_brief}, {col_prompt}, {col_transcript}, {col_model}, {col_provider}) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s) "
        "RETURNING {col_id}"
    ).format(
        table=sql.Identifier("analysis_briefs"),
        col_user=sql.Identifier("user_email"),
        col_name=sql.Identifier("name"),
        col_brief=sql.Identifier("brief"),
        col_prompt=sql.Identifier("prompt_text"),
        col_transcript=sql.Identifier("transcript"),
        col_model=sql.Identifier("model"),
        col_provider=sql.Identifier("provider"),
        col_id=sql.Identifier("id"),
    )

    params = (
        user_email,
        name,
        Jsonb(brief),
        prompt_text,
        Jsonb(transcript) if transcript is not None else None,
        model,
        provider,
    )
    return query, params


def build_get_operational_events_by_request_id_query(
    request_id: str,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query selecting the Operational events correlated to one
    request_id, ordered as a timeline.

    Ordering is (event_time ASC, id ASC): event_time is application-supplied
    from the emitting LogRecord, and id is the deterministic tie-breaker for
    events sharing an event_time, not a semantic timeline field. Neither id
    nor request_id is projected: id only participates in ORDER BY, and
    request_id is already known to the caller.

    Deliberately unpaginated: the caller reads one request's timeline whole.

    :param request_id: Correlation key to select on.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "SELECT {col_event_time}, {col_level}, {col_logger}, {col_event}, "
        "{col_app_id}, {col_provider}, {col_model}, {col_duration_ms}, "
        "{col_error_type}, {col_details}, {col_message} "
        "FROM {table} "
        "WHERE {col_request_id} = %s "
        "ORDER BY {col_event_time} ASC, {col_id} ASC"
    ).format(
        table=sql.Identifier("operational_events"),
        col_id=sql.Identifier("id"),
        col_event_time=sql.Identifier("event_time"),
        col_level=sql.Identifier("level"),
        col_logger=sql.Identifier("logger"),
        col_event=sql.Identifier("event"),
        col_request_id=sql.Identifier("request_id"),
        col_app_id=sql.Identifier("app_id"),
        col_provider=sql.Identifier("provider"),
        col_model=sql.Identifier("model"),
        col_duration_ms=sql.Identifier("duration_ms"),
        col_error_type=sql.Identifier("error_type"),
        col_details=sql.Identifier("details"),
        col_message=sql.Identifier("message"),
    )
    return query, (request_id,)


def build_get_analysis_brief_query(
    brief_id: int,
    user_email: Optional[str] = None,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to retrieve one analysis brief by ID.

    :param brief_id: ID of the brief.
    :param user_email: When given, the brief must also belong to this user.
    :return: Tuple of SQL query and parameters.
    """
    where = "{col_id} = %s"
    params: List[Any] = [brief_id]
    if user_email is not None:
        where += " AND {col_user} = %s"
        params.append(user_email)

    query = sql.SQL("SELECT {columns} FROM {table} WHERE " + where).format(
        columns=sql.SQL(", ").join(sql.Identifier(c) for c in _ANALYSIS_BRIEF_COLUMNS),
        table=sql.Identifier("analysis_briefs"),
        col_id=sql.Identifier("id"),
        col_user=sql.Identifier("user_email"),
    )
    return query, tuple(params)


def build_list_analysis_briefs_query(
    user_email: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 50,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to list analysis briefs, newest first, without the
    heavy JSONB and prompt columns.

    :param user_email: Optional filter on the owning user.
    :param status: Optional filter on the brief status.
    :param limit: Maximum number of rows returned.
    :return: Tuple of SQL query and parameters.
    """
    conditions = []
    params: List[Any] = []
    if user_email is not None:
        conditions.append("{col_user} = %s")
        params.append(user_email)
    if status is not None:
        conditions.append("{col_status} = %s")
        params.append(status)

    base_query = (
        "SELECT {col_id}, {col_user}, {col_name}, {col_status}, {col_approved} FROM {table}"
    )
    if conditions:
        base_query += " WHERE " + " AND ".join(conditions)
    base_query += " ORDER BY {col_approved} DESC LIMIT %s"
    params.append(limit)

    query = sql.SQL(base_query).format(
        table=sql.Identifier("analysis_briefs"),
        col_id=sql.Identifier("id"),
        col_user=sql.Identifier("user_email"),
        col_name=sql.Identifier("name"),
        col_status=sql.Identifier("status"),
        col_approved=sql.Identifier("approved_at"),
    )
    return query, tuple(params)


def build_update_analysis_brief_status_query(
    brief_id: int,
    status: str,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to change the status of an analysis brief.

    :param brief_id: ID of the brief.
    :param status: New status ('ready', 'consumed' or 'archived'; the table
        CHECK constraint refuses anything else).
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL("UPDATE {table} SET {col_status} = %s WHERE {col_id} = %s").format(
        table=sql.Identifier("analysis_briefs"),
        col_status=sql.Identifier("status"),
        col_id=sql.Identifier("id"),
    )
    return query, (status, brief_id)


# Columns an analysis run writes; every one but run_id is replaced on update.
_ANALYSIS_REPORT_COLUMNS = (
    "run_id",
    "brief_id",
    "user_email",
    "title",
    "status",
    "metadata",
    "plan",
    "state",
    "html",
    "started_at",
    "finished_at",
)


def build_upsert_analysis_report_query(
    run_id: str,
    brief_id: int,
    user_email: str,
    title: Optional[str],
    status: str,
    metadata: dict,
    plan: Optional[dict],
    state: Optional[dict],
    html: Optional[str],
    started_at: Optional[datetime],
    finished_at: Optional[datetime],
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to insert an analysis run, or update it when its
    run_id is already stored: a run is saved as it progresses.

    :param run_id: ID of the run.
    :param brief_id: ID of the brief the run analyses.
    :param user_email: Username (email) of the user who started the run.
    :param title: Title of the analysis.
    :param status: Run status (planning ... completed, failed, cancelled).
    :param metadata: Run metadata: metrics, task statuses, tokens, agents' errors (JSONB).
    :param plan: The plan the run follows (JSONB), if any.
    :param state: The run state: task outputs, insights, step errors (JSONB), if any.
    :param html: The report, once it exists.
    :param started_at: When the run started.
    :param finished_at: When the run ended, if it has.
    :return: Tuple of SQL query and parameters.
    """
    updated = [c for c in _ANALYSIS_REPORT_COLUMNS if c != "run_id"]
    query = sql.SQL(
        "INSERT INTO {table} ({columns}) VALUES ({values}) "
        "ON CONFLICT ({col_run}) DO UPDATE SET {updates}, {col_updated} = NOW()"
    ).format(
        table=sql.Identifier("analysis_reports"),
        columns=sql.SQL(", ").join(sql.Identifier(c) for c in _ANALYSIS_REPORT_COLUMNS),
        values=sql.SQL(", ").join(sql.Placeholder() for _ in _ANALYSIS_REPORT_COLUMNS),
        col_run=sql.Identifier("run_id"),
        updates=sql.SQL(", ").join(
            sql.SQL("{col} = EXCLUDED.{col}").format(col=sql.Identifier(c)) for c in updated
        ),
        col_updated=sql.Identifier("updated_at"),
    )

    params = (
        run_id,
        brief_id,
        user_email,
        title,
        status,
        Jsonb(metadata),
        Jsonb(plan) if plan is not None else None,
        Jsonb(state) if state is not None else None,
        html,
        started_at,
        finished_at,
    )
    return query, params


def build_get_analysis_report_html_query(
    run_id: str,
    user_email: str,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to retrieve the report of one analysis run of a user.

    :param run_id: ID of the run.
    :param user_email: The run must belong to this user.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "SELECT {col_html} FROM {table} WHERE {col_run} = %s AND {col_user} = %s"
    ).format(
        table=sql.Identifier("analysis_reports"),
        col_html=sql.Identifier("html"),
        col_run=sql.Identifier("run_id"),
        col_user=sql.Identifier("user_email"),
    )
    return query, (run_id, user_email)


def build_get_analysis_report_query(
    run_id: str,
    user_email: str,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to retrieve one analysis run of a user, every column
    included: its report, metadata, plan and state.

    :param run_id: ID of the run.
    :param user_email: The run must belong to this user.
    :return: Tuple of SQL query and parameters.
    """
    columns = ("id", *_ANALYSIS_REPORT_COLUMNS, "created_at", "updated_at")
    query = sql.SQL(
        "SELECT {columns} FROM {table} WHERE {col_run} = %s AND {col_user} = %s"
    ).format(
        columns=sql.SQL(", ").join(sql.Identifier(c) for c in columns),
        table=sql.Identifier("analysis_reports"),
        col_run=sql.Identifier("run_id"),
        col_user=sql.Identifier("user_email"),
    )
    return query, (run_id, user_email)


def build_list_analysis_reports_query(
    user_email: str,
    brief_id: Optional[int] = None,
    limit: int = 50,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to list a user's analysis runs, newest first, without
    the report and the heavy JSONB columns: only the tracked metrics are read.

    :param user_email: The owning user.
    :param brief_id: Optional filter on the analysed brief.
    :param limit: Maximum number of rows returned.
    :return: Tuple of SQL query and parameters.
    """
    where = "{col_user} = %s"
    params: List[Any] = [user_email]
    if brief_id is not None:
        where += " AND {col_brief} = %s"
        params.append(brief_id)
    params.append(limit)

    query = sql.SQL(
        "SELECT {col_run}, {col_brief}, {col_title}, {col_status}, {col_started}, "
        "{col_finished}, {col_metadata} -> 'metrics', {col_html} IS NOT NULL "
        "FROM {table} WHERE " + where + " ORDER BY {col_created} DESC LIMIT %s"
    ).format(
        table=sql.Identifier("analysis_reports"),
        col_run=sql.Identifier("run_id"),
        col_brief=sql.Identifier("brief_id"),
        col_title=sql.Identifier("title"),
        col_status=sql.Identifier("status"),
        col_started=sql.Identifier("started_at"),
        col_finished=sql.Identifier("finished_at"),
        col_metadata=sql.Identifier("metadata"),
        col_html=sql.Identifier("html"),
        col_user=sql.Identifier("user_email"),
        col_created=sql.Identifier("created_at"),
    )
    return query, tuple(params)


def build_get_previous_analysis_report_query(
    brief_id: int,
    run_id: str,
) -> Tuple[sql.Composed, Tuple[Any, ...]]:
    """
    Builds a SQL query to retrieve the metadata of the latest completed run of
    a brief other than `run_id`: the baseline a new run compares its metrics to.

    :param brief_id: ID of the brief.
    :param run_id: The current run, left out.
    :return: Tuple of SQL query and parameters.
    """
    query = sql.SQL(
        "SELECT {col_metadata} FROM {table} "
        "WHERE {col_brief} = %s AND {col_status} = %s AND {col_run} <> %s "
        "ORDER BY {col_finished} DESC NULLS LAST LIMIT 1"
    ).format(
        table=sql.Identifier("analysis_reports"),
        col_metadata=sql.Identifier("metadata"),
        col_brief=sql.Identifier("brief_id"),
        col_status=sql.Identifier("status"),
        col_run=sql.Identifier("run_id"),
        col_finished=sql.Identifier("finished_at"),
    )
    return query, (brief_id, "completed", run_id)
