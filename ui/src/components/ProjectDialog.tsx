import { useEffect, useId, useRef, useState } from 'react';
import { useI18n } from '../i18n';
import { MAX_NAME, MAX_NOTE } from '../projects';

/** "New project": a native modal dialog, so focus trapping, Esc and the top layer come for free. */
export function ProjectDialog({ onCreate, onClose }: { onCreate: (name: string, note: string) => void; onClose: () => void }) {
  const { t } = useI18n();
  const ref = useRef<HTMLDialogElement>(null);
  const [name, setName] = useState('');
  const [note, setNote] = useState('');
  const titleId = useId();

  useEffect(() => {
    // No close() on cleanup: removing the element leaves the top layer, and a close event fired
    // by StrictMode's second mount would end the dialog straight away.
    if (ref.current && !ref.current.open) ref.current.showModal();
  }, []);

  return (
    <dialog
      ref={ref}
      className="modal"
      aria-labelledby={titleId}
      onClose={onClose}
      onClick={(e) => {
        if (e.target === ref.current) ref.current.close(); // a click on the backdrop
      }}
    >
      <form
        className="form"
        onSubmit={(e) => {
          e.preventDefault();
          if (!name.trim()) return;
          onCreate(name, note);
          ref.current?.close();
        }}
      >
        <h2 id={titleId}>{t('side.projectNew')}</h2>
        <label>
          <span>{t('project.name')}</span>
          <input value={name} maxLength={MAX_NAME} onChange={(e) => setName(e.target.value)} autoFocus required />
        </label>
        <label>
          <span>{t('project.noteOptional')}</span>
          <textarea rows={3} value={note} maxLength={MAX_NOTE} onChange={(e) => setNote(e.target.value)} placeholder={t('project.notePlaceholder')} />
        </label>
        <div className="modal-actions">
          <button type="button" className="button secondary" onClick={() => ref.current?.close()}>
            {t('project.cancel')}
          </button>
          <button type="submit" className="button primary" disabled={!name.trim()}>
            {t('project.create')}
          </button>
        </div>
      </form>
    </dialog>
  );
}
