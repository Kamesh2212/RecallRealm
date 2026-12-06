//! Timestamps found in supported inputs, as unix milliseconds (UTC; inputs carry no zone
//! except ISO 8601 offsets).

/// Days since 1970-01-01 of a proleptic Gregorian date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: u32, d: u32) -> Option<i64> {
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

fn ms(y: i64, mo: u32, d: u32, h: u32, mi: u32, s: u32, frac_ms: u32) -> Option<i64> {
    if h > 23 || mi > 59 || s > 60 {
        return None;
    }
    let days = days_from_civil(y, mo, d)?;
    Some(((days * 24 + h as i64) * 60 + mi as i64) * 60_000 + s as i64 * 1000 + frac_ms as i64)
}

fn num<T: std::str::FromStr>(s: &str) -> Option<T> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

/// LongMemEval: `2023/05/30 (Tue) 23:40`.
pub fn longmemeval(s: &str) -> Option<i64> {
    let mut parts = s.split_whitespace();
    let date = parts.next()?;
    let mut d = date.split('/');
    let (y, mo, da) = (num(d.next()?)?, num(d.next()?)?, num(d.next()?)?);
    let clock = parts.find(|p| p.contains(':')).unwrap_or("00:00");
    let (h, mi) = clock.split_once(':')?;
    ms(y, mo, da, num(h)?, num(mi)?, 0, 0)
}

const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

/// LoCoMo: `1:56 pm on 8 May, 2023`.
pub fn locomo(s: &str) -> Option<i64> {
    let (clock, date) = s.split_once(" on ")?;
    let mut c = clock.split_whitespace();
    let (h, mi) = c.next()?.split_once(':')?;
    let (mut h, mi): (u32, u32) = (num(h)?, num(mi)?);
    match c.next().map(str::to_ascii_lowercase).as_deref() {
        Some("pm") if h < 12 => h += 12,
        Some("am") if h == 12 => h = 0,
        _ => {}
    }
    let date = date.replace(',', " ");
    let mut p = date.split_whitespace();
    let day = num(p.next()?)?;
    let month = p.next()?.to_ascii_lowercase();
    let mo = MONTHS.iter().position(|m| *m == month || m[..3] == month)? as u32 + 1;
    ms(num(p.next()?)?, mo, day, h, mi, 0, 0)
}

/// ISO 8601 / RFC 3339: `2026-12-05T21:12:04.894Z`, `2026-12-05T21:12:04+01:00`.
pub fn iso8601(s: &str) -> Option<i64> {
    let (date, rest) = s.split_once(['T', ' '])?;
    let mut d = date.split('-');
    let (y, mo, da) = (num(d.next()?)?, num(d.next()?)?, num(d.next()?)?);
    let zone_at = rest.find(['Z', 'z', '+', '-']).unwrap_or(rest.len());
    let (clock, zone) = rest.split_at(zone_at);
    let (hms, frac) = clock.split_once('.').unwrap_or((clock, ""));
    let mut t = hms.split(':');
    let (h, mi) = (num(t.next()?)?, num(t.next()?)?);
    let sec = t.next().map_or(Some(0), num)?;
    let frac_ms = if frac.is_empty() {
        0
    } else {
        let f: String = frac.chars().chain("000".chars()).take(3).collect();
        num(&f)?
    };
    let offset_min: i64 = match zone {
        "" | "Z" | "z" => 0,
        z => {
            let sign = if z.starts_with('-') { -1 } else { 1 };
            let (zh, zm) = z[1..].split_once(':').unwrap_or((&z[1..], "0"));
            sign * (num::<i64>(zh)? * 60 + num::<i64>(zm)?)
        }
    };
    Some(ms(y, mo, da, h, mi, sec, frac_ms)? - offset_min * 60_000)
}

/// Calendar date of a day count since 1970-01-01 (inverse of `days_from_civil`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

const WEEKDAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];

/// `2023/05/30 (Tue) 23:40` (UTC), the LongMemEval style, for chunk headers.
pub fn format_date(ms: i64) -> Option<String> {
    let days = ms.div_euclid(86_400_000);
    let mins = ms.rem_euclid(86_400_000) / 60_000;
    let (y, m, d) = civil_from_days(days);
    let wd = WEEKDAYS[days.rem_euclid(7) as usize];
    Some(format!(
        "{y:04}/{m:02}/{d:02} ({wd}) {:02}:{:02}",
        mins / 60,
        mins % 60
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        // 2023-05-30T23:40:00Z
        assert_eq!(
            longmemeval("2023/05/30 (Tue) 23:40"),
            Some(1_685_490_000_000)
        );
        assert_eq!(locomo("1:56 pm on 8 May, 2023"), Some(1_683_554_160_000));
        assert_eq!(
            locomo("12:05 am on 1 January, 2024"),
            Some(1_704_067_500_000)
        );
        assert_eq!(iso8601("2026-12-05T21:12:04.894Z"), Some(1_796_505_124_894));
        assert_eq!(
            iso8601("2026-12-05T22:12:04.894+01:00"),
            Some(1_796_505_124_894)
        );
        assert_eq!(iso8601("1970-01-01T00:00:00Z"), Some(0));
        for s in [
            "2023/05/30 (Tue) 23:40",
            "2024/02/29 (Thu) 00:05",
            "1969/12/31 (Wed) 12:00",
        ] {
            assert_eq!(format_date(longmemeval(s).unwrap()).as_deref(), Some(s));
        }
        for bad in [
            "",
            "yesterday",
            "2023/13/01 (x) 10:00",
            "25:00 pm on 8 May, 2023",
        ] {
            assert_eq!(
                longmemeval(bad).or(locomo(bad)).or(iso8601(bad)),
                None,
                "{bad}"
            );
        }
    }
}
