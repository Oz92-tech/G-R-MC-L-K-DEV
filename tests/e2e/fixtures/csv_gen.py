"""Deterministic POS CSV generators (valid & invalid) matching PROJECT.md § Interface Contracts."""

from __future__ import annotations

from pathlib import Path


def make_minimal_pos_csv() -> bytes:
    """Valid minimal CSV containing only required columns (omits total_try, zone_id, order_id)."""
    content = (
        "timestamp,product,category,quantity,unit_price_try\n"
        "2026-12-07 09:15:00,Filtre Kahve,Sicak Icecek,2,110.0\n"
        "2026-12-07 10:30:00,Kruvasan,Tatli,1,95.0\n"
        "2026-12-07 18:10:00,Iced Latte,Soguk Icecek,3,140.0\n"
    )
    return content.encode("utf-8")


def make_full_turkish_pos_csv(bom: bool = False, mixed_case_headers: bool = False) -> bytes:
    """Valid POS CSV with Turkish UTF-8 characters, optional columns, ISO-8601 & SQL timestamps."""
    headers = (
        "TimeStamp,Product,Category,Quantity,Unit_Price_TRY,Total_TRY,Zone_ID,Order_ID"
        if mixed_case_headers
        else "timestamp,product,category,quantity,unit_price_try,total_try,zone_id,order_id"
    )
    rows = [
        headers,
        "2026-12-07T08:45:00+03:00,Türk Kahvesi,Kahve,2,90.00,180.00,coffee_bar,ORD-1001",
        "2026-12-07 12:15:00,Çilekli Cheesecake,Tatlı,1,165.50,165.50,coffee_bar,ORD-1002",
        "2026-12-07T14:20:00Z,Soğuk Sandviç,Sandviç,3,130.00,390.00,grab_and_go,ORD-1003",
        "2026-12-07 18:05:00,Buzlu Americano,Kahve,4,125.00,500.00,coffee_bar,ORD-1004",
    ]
    text = "\n".join(rows) + "\n"
    encoding = "utf-8-sig" if bom else "utf-8"
    return text.encode(encoding)


def make_market_pos_csv() -> bytes:
    """Valid POS CSV tailored for market zones."""
    content = (
        "timestamp,product,category,quantity,unit_price_try,total_try,zone_id,order_id\n"
        "2026-12-07 11:00:00,Organik Elma 1kg,Taze Gida,2,75.0,150.0,fresh_produce,MKT-201\n"
        "2026-12-07 13:20:00,Soguk Kahve 250ml,Icecek & Atistirmalik,5,60.0,300.0,beverages_snacks,MKT-202\n"
        "2026-12-07 18:30:00,Bitter Cikolata,Kasa Kuyrugu,3,45.0,135.0,checkout_corridor,MKT-203\n"
    )
    return content.encode("utf-8")


def make_empty_csv() -> bytes:
    """0-byte CSV payload."""
    return b""


def make_header_only_csv() -> bytes:
    """CSV with valid headers but zero data rows."""
    return b"timestamp,product,category,quantity,unit_price_try\n"


def make_missing_column_csv() -> bytes:
    """CSV missing required `unit_price_try` column."""
    content = (
        "timestamp,product,category,quantity\n"
        "2026-12-07 09:00:00,Latte,Kahve,2\n"
    )
    return content.encode("utf-8")


def make_invalid_quantity_row2_csv() -> bytes:
    """Row 1 valid, row 2 has quantity=0 (for atomic rollback verification)."""
    content = (
        "timestamp,product,category,quantity,unit_price_try\n"
        "2026-12-07 10:00:00,Gecerli Urun,Kahve,2,100.0\n"
        "2026-12-07 10:05:00,Hatali Miktar,Kahve,0,100.0\n"
    )
    return content.encode("utf-8")


def make_negative_price_row2_csv() -> bytes:
    """Row 1 valid, row 2 has unit_price_try < 0 (for atomic rollback verification)."""
    content = (
        "timestamp,product,category,quantity,unit_price_try\n"
        "2026-12-07 10:00:00,Gecerli Urun,Kahve,1,120.0\n"
        "2026-12-07 10:10:00,Negatif Fiyat,Kahve,1,-25.0\n"
    )
    return content.encode("utf-8")


def make_bad_timestamp_csv() -> bytes:
    """CSV with malformed timestamp."""
    content = (
        "timestamp,product,category,quantity,unit_price_try\n"
        "not-a-timestamp,Latte,Kahve,1,110.0\n"
    )
    return content.encode("utf-8")


def make_non_utf8_binary_csv() -> bytes:
    """Corrupt non-UTF-8 byte sequence."""
    return b"timestamp,product,category,quantity,unit_price_try\n\xff\xfe\x80\x81\x99,bad,cat,1,10\n"


def write_csv_bytes(path: Path | str, data: bytes) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return out_path
