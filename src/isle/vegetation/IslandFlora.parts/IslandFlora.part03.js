			this.microQueue.sort( ( a, b ) => a[ 2 ] - b[ 2 ] );
			if ( this.microCells.size > 900 ) {

				for ( const key of this.microCells.keys() ) {

					const [ x, z ] = key.split( ',' ).map( Number );
					if ( Math.abs( x - ucx ) > n + 6 || Math.abs( z - ucz ) > n + 6 ) this.microCells.delete( key );

				}

			}

		}

		const t0 = performance.now();
		while ( ( this.macroQueue.length || this.microQueue.length ) && performance.now() - t0 < budgetMs ) {

			if ( this.microQueue.length ) {

				const [ cx, cz ] = this.microQueue.shift();
				const cell = this._generateMicroCell( cx, cz );
				this.microCells.set( cx + ',' + cz, cell );
				if ( ! cell.empty ) this._microDirty = true;

			}
			if ( this.macroQueue.length && performance.now() - t0 < budgetMs ) {

				const [ cx, cz ] = this.macroQueue.shift();
				const cell = this._generateMacroCell( cx, cz );
				this.macroCells.set( cx + ',' + cz, cell );
				if ( ! cell.empty ) this._macroDirty = true;

			}

		}

		this._tick = ( this._tick + 1 ) & 3;
		if ( this._macroDirty && ( ! this.macroQueue.length || this._tick === 0 || offsetMoved ) ) this._rebuildMacro( vx, vz );
		if ( this._microDirty && ( ! this.microQueue.length || this._tick === 2 || offsetMoved ) ) this._rebuildMicro( vx, vz );

	}

}
