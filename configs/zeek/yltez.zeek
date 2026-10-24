# YL tez Zeek ayarları (K21): uzun bağlantılar için 300 sn'de bir ara kayıt (conn_long.log)
redef LongConnection::default_durations = LongConnection::Durations(5min);
redef LongConnection::repeat_last_duration = T;
redef LongConnection::do_notice = F;
