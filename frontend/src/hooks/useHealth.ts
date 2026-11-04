import { useState, useEffect, useCallback } from 'react';
import { getHealth } from '../services/api';

export interface HealthState {
  online: boolean;
  loading: boolean;
  version?: string;
  timestamp?: string;
  error?: string;
}

export function useHealth(): HealthState & { check: () => void } {
  const [state, setState] = useState<HealthState>({
    online: false,
    loading: true,
  });

  const check = useCallback(() => {
    getHealth()
      .then(data => {
        setState({
          online: data.status === 'ok',
          loading: false,
          version: data.version,
          timestamp: data.timestamp,
        });
      })
      .catch(err => {
        setState({
          online: false,
          loading: false,
          error: err.message || 'Backend unreachable',
        });
      });
  }, []);

  useEffect(() => {
    check();
    const timer = setInterval(check, 30000);
    return () => clearInterval(timer);
  }, [check]);

  return { ...state, check };
}
