import React, { useEffect, useRef, useState } from 'react';
import { api, MoleculeRecord } from '../api/client';

declare global {
  interface Window {
    $3Dmol?: {
      createViewer: (el: HTMLElement, cfg: Record<string, unknown>) => {
        clear: () => void;
        addModel: (data: string, fmt: string) => void;
        setStyle: (sel: Record<string, unknown>, style: Record<string, unknown>) => void;
        zoomTo: () => void;
        render: () => void;
        spin: (on: boolean) => void;
      };
    };
  }
}

interface Props {
  campaignId: string;
  molecule: MoleculeRecord | null;
}

export const MoleculeViewer3D: React.FC<Props> = ({ campaignId, molecule }) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<ReturnType<NonNullable<Window['$3Dmol']>['createViewer']> | null>(null);
  const [spinning, setSpinning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [atomCount, setAtomCount] = useState<number | null>(null);

  useEffect(() => {
    if (!molecule || !containerRef.current) return;
    let cancelled = false;
    setError(null);

    api
      .getMoleculeXYZ(campaignId, molecule.id)
      .then((xyz) => {
        if (cancelled || !containerRef.current) return;
        const firstLine = xyz.trim().split('\n')[0];
        setAtomCount(Number.parseInt(firstLine, 10) || null);

        if (!window.$3Dmol) {
          setError('3Dmol.js script did not load (check internet access or bundle locally).');
          return;
        }
        if (!viewerRef.current) {
          viewerRef.current = window.$3Dmol.createViewer(containerRef.current, {
            backgroundColor: '#0b1118',
          });
        }
        const v = viewerRef.current;
        v.clear();
        v.addModel(xyz, 'xyz');
        v.setStyle({}, { stick: { radius: 0.16, colorscheme: 'Jmol' }, sphere: { scale: 0.27, colorscheme: 'Jmol' } });
        v.zoomTo();
        v.render();
      })
      .catch((err) => {
        if (!cancelled) setError(String(err));
      });

    return () => {
      cancelled = true;
    };
  }, [campaignId, molecule?.id]);

  const toggleSpin = () => {
    const next = !spinning;
    setSpinning(next);
    viewerRef.current?.spin(next);
  };

  return (
    <div className="card">
      <div className="card-title">
        <span>3D Host–CO2 Complex Viewer</span>
        <div className="row">
          {atomCount && <span className="badge">{atomCount} atoms</span>}
          <button className="btn btn-sm" onClick={toggleSpin} disabled={!molecule}>
            {spinning ? 'Stop Spin' : 'Spin'}
          </button>
        </div>
      </div>

      {!molecule ? (
        <div style={{ height: 280, display: 'grid', placeItems: 'center' }} className="muted">
          Select a molecule from the table or Pareto chart to inspect its 3D complex.
        </div>
      ) : (
        <>
          <div style={{ marginBottom: 8 }}>
            <strong>{molecule.name || molecule.id}</strong>{' '}
            <span className="mono muted" style={{ fontSize: 12 }}>
              {molecule.canonical_smiles}
            </span>
          </div>
          {error ? (
            <div style={{ height: 260, display: 'grid', placeItems: 'center', color: 'var(--rose)' }}>{error}</div>
          ) : (
            <div
              ref={containerRef}
              style={{
                width: '100%',
                height: 280,
                position: 'relative',
                borderRadius: 8,
                overflow: 'hidden',
                border: '1px solid var(--border)',
              }}
            />
          )}
        </>
      )}
    </div>
  );
};
