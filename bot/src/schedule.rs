//! The times of a job. A time is in Unix seconds, and `offset` is the local time minus UTC in seconds.

use serde::{Deserialize, Serialize};
use std::fmt;

const DAY: i64 = 86_400;
const DAYS: [&str; 7] = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
const EVERY_DAY: u8 = 0b111_1111;
const WEEKDAYS: u8 = 0b001_1111;
const MIN_INTERVAL: i64 = 15 * 60;
const MAX_INTERVAL: i64 = 365 * DAY;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum Schedule {
    /// Local time in seconds.
    Once(i64),
    /// Bit 0 of `days` is Monday. `time` is in seconds after midnight.
    Week { days: u8, time: i64 },
    /// Seconds
    Every(i64),
}

impl Schedule {
    pub fn parse(text: &str) -> Result<Schedule, String> {
        // The model writes a comma or a space between the parts of a list.
        let text = text.to_lowercase().replace(',', " ");
        let words: Vec<&str> = text.split_whitespace().collect();
        let schedule = match words[..] {
            ["once", date, time] => parse_time(&format!("{date} {time}")).map(Schedule::Once),
            ["daily", time] => clock(time).map(|time| Schedule::Week { days: EVERY_DAY, time }),
            ["weekdays", time] => clock(time).map(|time| Schedule::Week { days: WEEKDAYS, time }),
            ["weekly", ref days @ .., time] if !days.is_empty() => {
                let days = days.iter().try_fold(0, |all, name| Some(all | 1 << day(name)?));
                days.zip(clock(time)).map(|(days, time)| Schedule::Week { days, time })
            }
            ["every", interval] => {
                let unit =
                    interval.strip_suffix('m').map(|n| (n, 60)).or(interval.strip_suffix('h').map(|n| (n, 3600)));
                let seconds = unit.and_then(|(n, unit)| n.parse::<i64>().ok()?.checked_mul(unit));
                if seconds.is_some_and(|s| s < MIN_INTERVAL) {
                    return Err("The shortest interval is 15 minutes.".into());
                }
                seconds.filter(|s| *s <= MAX_INTERVAL).map(Schedule::Every)
            }
            _ => None,
        };
        schedule.ok_or_else(|| {
            "Use a time such as `once 2027-01-31 18:00`, `daily 07:00`, `weekdays 08:15`, `weekly mon,fri 18:00`, or `every 2h`."
                .into()
        })
    }

    /// Reads a command such as `18:00 call Lan`, `20m call Lan`, or `weekly mon,fri 18:00 call Lan`.
    /// Returns the schedule and the other text.
    pub fn parse_command(text: &str, now: i64, offset: i32) -> Result<(Schedule, &str), String> {
        let local = now + offset as i64;
        let short = |text: &str| {
            if let Some(time) = clock(text) {
                let today = local.div_euclid(DAY) * DAY + time;
                return Some(Schedule::Once(if today > local { today } else { today + DAY }));
            }
            let (n, unit) = text.strip_suffix('m').map(|n| (n, 60)).or(text.strip_suffix('h').map(|n| (n, 3600)))?;
            Some(Schedule::Once(local + number(n).filter(|n| *n > 0)? * unit))
        };
        let text = text.trim();
        let ends = text.match_indices(char::is_whitespace).map(|(i, _)| i).chain([text.len()]);
        for end in ends.take(10) {
            let (time, rest) = text.split_at(end);
            let found = short(time).or_else(|| Schedule::parse(time).ok());
            if let Some(schedule) = found.or_else(|| Schedule::parse(&format!("once {time}")).ok()) {
                return Ok((schedule, rest.trim()));
            }
        }
        Schedule::parse("").map(|schedule| (schedule, text))
    }

    /// The first time after `after`. `None` if a single time is over.
    pub fn next(&self, after: i64, offset: i32) -> Option<i64> {
        let offset = offset as i64;
        let local = after + offset;
        let next = match self {
            Schedule::Once(time) => Some(*time).filter(|t| *t > local),
            Schedule::Every(seconds) => Some(local + seconds),
            Schedule::Week { days, time } => {
                let today = local.div_euclid(DAY);
                (today..=today + 7)
                    .filter(|d| days >> weekday(*d) & 1 == 1)
                    .map(|d| d * DAY + time)
                    .find(|t| *t > local)
            }
        };
        next.map(|t| t - offset)
    }
}

impl TryFrom<String> for Schedule {
    type Error = String;

    fn try_from(text: String) -> Result<Schedule, String> {
        Schedule::parse(&text)
    }
}

impl From<Schedule> for String {
    fn from(schedule: Schedule) -> String {
        schedule.to_string()
    }
}

/// The same text form that `parse` reads.
impl fmt::Display for Schedule {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Schedule::Once(time) => write!(f, "once {}", &format_time(*time, 0)[4..]),
            Schedule::Every(s) if s % 3600 == 0 => write!(f, "every {}h", s / 3600),
            Schedule::Every(s) => write!(f, "every {}m", s / 60),
            Schedule::Week { days, time } => {
                match *days {
                    EVERY_DAY => write!(f, "daily")?,
                    WEEKDAYS => write!(f, "weekdays")?,
                    days => {
                        let names: Vec<&str> = (0..7).filter(|d| days >> d & 1 == 1).map(|d| &DAYS[d][..3]).collect();
                        write!(f, "weekly {}", names.join(","))?;
                    }
                }
                write!(f, " {:02}:{:02}", time / 3600, time / 60 % 60)
            }
        }
    }
}

/// Local time such as `Tue 2026-12-22 16:20`
pub fn format_time(time: i64, offset: i32) -> String {
    let local = time + offset as i64;
    let (days, minutes) = (local.div_euclid(DAY), local.rem_euclid(DAY) / 60);
    let name = DAYS[weekday(days)];
    let (y, m, d) = date(days);
    format!("{}{} {y:04}-{m:02}-{d:02} {:02}:{:02}", name[..1].to_uppercase(), &name[1..3], minutes / 60, minutes % 60)
}

/// The time that the model gets before each message, such as `[Tuesday 2026-12-22 16:20]`
pub fn stamp(time: i64, offset: i32) -> String {
    let name = DAYS[weekday((time + offset as i64).div_euclid(DAY))];
    format!("[{}{}{}]", name[..1].to_uppercase(), &name[1..], &format_time(time, offset)[3..])
}

/// Reads an offset such as `+07:00` or `-03:30` in seconds.
pub fn parse_offset(text: &str) -> Option<i32> {
    let sign = if text.starts_with('-') { -1 } else { 1 };
    clock(text.strip_prefix(['+', '-'])?).map(|seconds| seconds as i32 * sign)
}

/// Reads `2026-12-22 16:20` as seconds, without an offset.
fn parse_time(text: &str) -> Option<i64> {
    let (day, time) = text.split_once(' ')?;
    let mut parts = day.split('-').map(number);
    let (y, m, d) = (parts.next()??, parts.next()??, parts.next()??);
    if parts.next().is_some() || !(1970..=9999).contains(&y) {
        return None;
    }
    let days = days(y, m, d);
    // An incorrect date, such as 31 April, gives a different date.
    (date(days) == (y, m, d)).then_some(days * DAY + clock(time)?)
}

/// Seconds after midnight for `7:05` or `07:05`
fn clock(text: &str) -> Option<i64> {
    let (h, m) = text.split_once(':')?;
    let (h, m) = (number(h)?, number(m).filter(|_| m.len() == 2)?);
    (h < 24 && m < 60).then_some(h * 3600 + m * 60)
}

fn number(text: &str) -> Option<i64> {
    let digits = (1..=4).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_digit());
    digits.then(|| text.parse().ok())?
}

fn day(name: &str) -> Option<usize> {
    DAYS.iter().position(|day| name.len() >= 3 && day.starts_with(name))
}

/// 0 is Monday. Day 0 of Unix time was a Thursday.
fn weekday(days: i64) -> usize {
    (days + 3).rem_euclid(7) as usize
}

/// Days from 1970-01-01 to a date of the Gregorian calendar. The year starts in March, so a leap day is its last day.
fn days(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let day_of_year = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    365 * y + y / 4 - y / 100 + y / 400 + day_of_year - 719_468
}

/// The opposite of `days`
fn date(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let (era, day) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let m = if month < 10 { month + 3 } else { month - 9 };
    (era * 400 + year + (m <= 2) as i64, m, day - (153 * month + 2) / 5 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFFSET: i32 = 7 * 3600;

    /// `date` is a local time such as `2026-12-22 16:20`.
    fn at(date: &str) -> i64 {
        parse_time(date).unwrap() - OFFSET as i64
    }

    /// The next `count` times of a schedule as local text.
    fn times(schedule: &str, after: &str, count: usize) -> Vec<String> {
        let schedule = Schedule::parse(schedule).unwrap();
        let mut now = at(after);
        let mut out = vec![];
        for _ in 0..count {
            let Some(next) = schedule.next(now, OFFSET) else { break };
            assert!(next > now);
            out.push(format_time(next, OFFSET));
            now = next;
        }
        out
    }

    #[test]
    fn formats_known_times() {
        assert_eq!(format_time(0, 0), "Thu 1970-01-01 00:00");
        assert_eq!(format_time(1_798_000_000, 0), "Wed 2026-12-23 04:26");
        assert_eq!(format_time(1_709_164_800, 0), "Thu 2024-02-29 00:00");
        assert_eq!(format_time(at("2026-12-22 16:20"), OFFSET), "Tue 2026-12-22 16:20");
    }

    #[test]
    fn dates_agree_for_800_years() {
        for day in 0..292_194 {
            let (y, m, d) = date(day);
            assert!((1..=12).contains(&m) && (1..=31).contains(&d));
            assert_eq!(days(y, m, d), day);
        }
    }

    #[test]
    fn single_time_occurs_once() {
        assert_eq!(times("once 2026-12-24 18:00", "2026-12-22 16:20", 3), ["Thu 2026-12-24 18:00"]);
        assert!(times("once 2026-12-22 16:20", "2026-12-22 16:20", 1).is_empty());
        assert!(times("once 2026-12-01 18:00", "2026-12-22 16:20", 1).is_empty());
    }

    #[test]
    fn daily_continues_after_the_year() {
        let expected = ["Thu 2026-12-31 07:00", "Fri 2027-01-01 07:00", "Sat 2027-01-02 07:00"];
        assert_eq!(times("daily 07:00", "2026-12-31 06:59", 3), expected);
        assert_eq!(times("daily 07:00", "2026-12-31 07:00", 1), ["Fri 2027-01-01 07:00"]);
    }

    #[test]
    fn local_day_differs_from_utc_day() {
        // 01:00 in this zone is 18:00 of the day before in UTC.
        assert_eq!(times("weekly wed 01:00", "2026-12-22 16:20", 1), ["Wed 2026-12-23 01:00"]);
        assert_eq!(times("daily 23:30", "2026-12-22 23:00", 1), ["Tue 2026-12-22 23:30"]);
    }

    #[test]
    fn weekly_uses_each_day() {
        let expected = ["Thu 2026-12-24 06:30", "Mon 2026-12-28 06:30", "Thu 2026-12-31 06:30"];
        assert_eq!(times("weekly mon,thu 06:30", "2026-12-22 16:20", 3), expected);
        assert_eq!(times("weekly tue 16:20", "2026-12-22 16:20", 1), ["Tue 2026-12-29 16:20"]);
        assert_eq!(times("weekdays 08:00", "2026-12-25 09:00", 1), ["Mon 2026-12-28 08:00"]);
    }

    #[test]
    fn leap_day_is_a_day() {
        assert_eq!(times("daily 10:00", "2028-02-28 11:00", 2), ["Tue 2028-02-29 10:00", "Wed 2028-03-01 10:00"]);
        assert!(Schedule::parse("once 2027-02-29 10:00").is_err());
        assert!(Schedule::parse("once 2028-02-29 10:00").is_ok());
    }

    #[test]
    fn interval_starts_at_the_last_time() {
        assert_eq!(times("every 30m", "2026-12-22 16:20", 2), ["Tue 2026-12-22 16:50", "Tue 2026-12-22 17:20"]);
        assert_eq!(times("every 2h", "2026-12-22 23:20", 1), ["Wed 2026-12-23 01:20"]);
    }

    #[test]
    fn accepts_small_differences_of_the_model() {
        for (text, same) in [
            ("Weekly Sun,20:00", "weekly sun 20:00"),
            ("weekly mon, thu 6:30", "weekly mon,thu 06:30"),
            ("weekly monday,thursday 06:30", "weekly mon,thu 06:30"),
            (" daily  7:05 ", "daily 07:05"),
            ("weekly thu,mon,thu 06:30", "weekly mon,thu 06:30"),
            ("weekly mon,tue,wed,thu,fri 09:00", "weekdays 09:00"),
            ("every 120m", "every 2h"),
        ] {
            assert_eq!(Schedule::parse(text).unwrap(), Schedule::parse(same).unwrap(), "{text}");
            assert_eq!(Schedule::parse(text).unwrap().to_string(), same);
        }
    }

    #[test]
    fn reads_commands() {
        for (text, schedule, rest) in [
            ("18:00 call Lan", "once 2026-12-22 18:00", "call Lan"),
            ("9:00 call Lan", "once 2026-12-23 09:00", "call Lan"),
            ("20m check the oven", "once 2026-12-22 16:40", "check the oven"),
            ("daily 07:00  take 2 pills", "daily 07:00", "take 2 pills"),
            ("weekly mon, thu 6:30 run", "weekly mon,thu 06:30", "run"),
            ("2026-12-24 18:00 dinner", "once 2026-12-24 18:00", "dinner"),
            ("every 2h drink water", "every 2h", "drink water"),
            ("weekdays 08:15", "weekdays 08:15", ""),
        ] {
            let (found, other) = Schedule::parse_command(text, at("2026-12-22 16:20"), OFFSET).unwrap();
            assert_eq!((found.to_string().as_str(), other), (schedule, rest), "{text}");
        }
        for text in ["", "call Lan", "call Lan at 18:00", "0m x", "é 18:00"] {
            assert!(Schedule::parse_command(text, 0, 0).is_err(), "{text}");
        }
    }

    #[test]
    fn reads_an_offset() {
        assert_eq!(parse_offset("+07:00"), Some(OFFSET));
        assert_eq!(parse_offset("-03:30"), Some(-12_600));
        assert_eq!((parse_offset("07:00"), parse_offset("+7"), parse_offset("")), (None, None, None));
        assert_eq!(stamp(at("2026-12-22 16:20"), OFFSET), "[Tuesday 2026-12-22 16:20]");
    }

    #[test]
    fn refuses_incorrect_text() {
        for text in [
            "",
            "daily",
            "daily 24:00",
            "daily 12:60",
            "daily 7",
            "daily 07:00 08:00",
            "weekly 07:00",
            "weekly xyz 07:00",
            "once 2026-13-01 10:00",
            "once 2026-00-10 10:00",
            "once 2026-04-31 10:00",
            "once 10:00",
            "once tomorrow 10:00",
            "every 14m",
            "every 0h",
            "every -5h",
            "every 99999999999999999999h",
            "every 5",
            "every m",
            "every é",
            "monthly 07:00",
            "once 99999999999-01-01 10:00",
            "daily é7:00",
            "daily +7:00",
        ] {
            assert!(Schedule::parse(text).is_err(), "{text}");
        }
    }
}
