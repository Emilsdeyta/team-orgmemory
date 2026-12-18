import { useState, type FormEvent } from 'react';
import { api, ApiError } from '../api';
import { useI18n } from '../i18n';
import type { Me } from '../types';
import { Icon } from './Icon';

export function LoginView({ onLogin, onLang }: { onLogin: (me: Me) => void; onLang: (lang: 'az' | 'en') => void }) {
  const { t, lang } = useI18n();
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!username.trim() || !password || busy) return;
    setBusy(true);
    setError(null);
    try {
      onLogin(await api.login(username.trim(), password));
    } catch (err) {
      const status = err instanceof ApiError ? err.status : 0;
      setError(status === 401 ? t('login.wrong') : status === 429 ? t('login.locked') : t('login.failed'));
      setPassword('');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="login">
      <form className="login-card" onSubmit={submit} noValidate>
        <div className="brand">
          <span className="brand-mark" aria-hidden>
            <Icon name="clock" size={17} />
          </span>
          <strong>OrgMemory</strong>
        </div>
        <div>
          <h1>{t('login.title')}</h1>
          <p className="muted">{t('login.body')}</p>
        </div>
        <label>
          {t('login.username')}
          <input
            name="username"
            autoComplete="username"
            autoCapitalize="none"
            spellCheck={false}
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            autoFocus
          />
        </label>
        <label>
          {t('login.password')}
          <input
            name="password"
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        {error && (
          <p className="login-error" role="alert">
            <Icon name="alert" size={14} /> {error}
          </p>
        )}
        <button className="button primary" type="submit" disabled={busy || !username.trim() || !password}>
          {busy ? t('login.busy') : t('login.submit')}
        </button>
        <div className="segmented-small login-lang" role="radiogroup" aria-label={t('side.language')}>
          <button type="button" role="radio" aria-checked={lang === 'az'} onClick={() => onLang('az')}>
            AZ
          </button>
          <button type="button" role="radio" aria-checked={lang === 'en'} onClick={() => onLang('en')}>
            EN
          </button>
        </div>
      </form>
    </div>
  );
}
