import {
	Vector3, Color, IcosahedronGeometry, InstancedBufferGeometry,
	Float32BufferAttribute, InstancedInterleavedBuffer, InterleavedBufferAttribute,
} from '../engine/index.js';
import { SRGBColorSpace } from '../engine/math/index.js';
import { mulberry32 } from './FloraTextures.js';

export const FLORA_RECORD = 12; // aPosScale (4), aQuat (4), aColorScale (4)

const clamp01 = ( x ) => Math.min( 1, Math.max( 0, x ) );
// Author botanical colors in sRGB and store as physically-accurate linear RGB
const col = ( r, g, b ) => new Color().setRGB( r, g, b, SRGBColorSpace );

// Mesh builder packing (cardX, cardY, cardSize, sway) into `aFlora` (vec4f)
// Convention: uv.x > 1.5 marks solid non-alpha-tested bark/wood/stone/solid-blade geometry.
class FloraBuilder {

	constructor() {

		this.pos = [];
		this.nor = [];
		this.uv = [];
		this.col = [];
		this.flora = []; // x: cardX, y: cardY, z: cardSize, w: sway
		this.idx = [];
		this.n = 0;

	}

	v( px, py, pz, nx, ny, nz, u, w, c, sway, cx = 0, cy = 0, cs = 0 ) {

		this.pos.push( px, py, pz );
		this.nor.push( nx, ny, nz );
		this.uv.push( u, w );
		this.col.push( c.r, c.g, c.b );
		this.flora.push( cx, cy, cs, sway );
		return this.n ++;

	}

	quad( a, b, c, d ) {

		this.idx.push( a, b, c, a, c, d );

	}

	// Oriented non-billboard quad (petals, moss strips, etc.)
	plane( px, py, pz, w, h, yaw, pitch, c, swayTop = 0, swayBot = 0, nrm = null, u0 = 2.0, u1 = 2.5, v0 = 0, v1 = 1 ) {

		const cy = Math.cos( yaw ), sy = Math.sin( yaw );
		const cp = Math.cos( pitch ), sp = Math.sin( pitch );
		const rx = cy * w * 0.5, rz = sy * w * 0.5;
		const ux = - sy * sp * h, uy = cp * h, uz = cy * sp * h;
		const nx = nrm ? nrm.x : - sy * cp;
		const ny = nrm ? nrm.y : sp;
		const nz = nrm ? nrm.z : cy * cp;
		const a = this.v( px - rx, py, pz - rz, nx, ny, nz, u0, v0, c, swayBot );
		const b = this.v( px + rx, py, pz + rz, nx, ny, nz, u1, v0, c, swayBot );
		const d = this.v( px + rx + ux, py + uy, pz + rz + uz, nx, ny, nz, u1, v1, c, swayTop );
		const e = this.v( px - rx + ux, py + uy, pz - rz + uz, nx, ny, nz, u0, v1, c, swayTop );
		this.quad( a, b, d, e );

	}

	// Hanging curtain quad (top attached at py, hangs downward by h; uv.y=0 at top, uv.y=1 at bottom)
	curtain( px, py, pz, w, h, yaw, c, swayAmp = 0.08 ) {

		const rx = Math.cos( yaw ) * w * 0.5;
		const rz = Math.sin( yaw ) * w * 0.5;
		const nx = - Math.sin( yaw );
		const nz = Math.cos( yaw );
		const segs = 3;
		let prev = null;
		for ( let i = 0; i <= segs; i ++ ) {

			const t = i / segs;
			const y = py - h * t;
			const sw = swayAmp * t * t;
			const ct = c.clone().multiplyScalar( 1.0 - 0.14 * t );
			const a = this.v( px - rx, y, pz - rz, nx, 0.25, nz, 0, t, ct, sw );
			const b = this.v( px + rx, y, pz + rz, nx, 0.25, nz, 1, t, ct, sw );
			if ( prev ) this.quad( prev[ 0 ], prev[ 1 ], b, a );
			prev = [ a, b ];

		}

	}

	leafCard( px, py, pz, size, rot, nrm, c, sway ) {

		const cr = Math.cos( rot ), sr = Math.sin( rot );
		const corners = [
			[ - 0.5, - 0.5, 0, 1 ],
			[ 0.5, - 0.5, 1, 1 ],
			[ 0.5, 0.5, 1, 0 ],
			[ - 0.5, 0.5, 0, 0 ],
		];
		const v = [];
		for ( const [ u, d, tx, ty ] of corners ) {

			v.push( this.v(
				px, py, pz,
				nrm.x, nrm.y, nrm.z,
				tx, ty, c, sway,
				u * cr - d * sr, u * sr + d * cr, size
			) );

		}
		this.quad( v[ 0 ], v[ 1 ], v[ 2 ], v[ 3 ] );

	}

	tube( pts, radii, sides, colAt, swayAt ) {

		let prev = null;
		for ( let i = 0; i < pts.length; i ++ ) {

			const t = i / ( pts.length - 1 );
			const tang = new Vector3().subVectors( pts[ Math.min( i + 1, pts.length - 1 ) ], pts[ Math.max( i - 1, 0 ) ] ).normalize();
			if ( tang.lengthSq() < 1e-6 ) tang.set( 0, 1, 0 );
			const a = new Vector3( 1, 0, 0 ).cross( tang ).normalize();
			if ( a.lengthSq() < 1e-6 ) a.set( 0, 0, 1 ).cross( tang ).normalize();
			const b = new Vector3().crossVectors( a, tang ).normalize();
			const ring = [];
			const c = colAt( t );
			const sw = swayAt( t );
			for ( let s = 0; s <= sides; s ++ ) {

				const ang = ( s / sides ) * Math.PI * 2;
				const nx = a.x * Math.cos( ang ) + b.x * Math.sin( ang );
				const ny = a.y * Math.cos( ang ) + b.y * Math.sin( ang );
				const nz = a.z * Math.cos( ang ) + b.z * Math.sin( ang );
				ring.push( this.v(
					pts[ i ].x + nx * radii[ i ],
					pts[ i ].y + ny * radii[ i ],
					pts[ i ].z + nz * radii[ i ],
					nx, ny, nz,
					2 + s / sides, t,
					c, sw
				) );

			}
			if ( prev ) {

				for ( let s = 0; s < sides; s ++ ) this.quad( prev[ s ], prev[ s + 1 ], ring[ s + 1 ], ring[ s ] );

			}
			prev = ring;

		}

	}

	// Curved botanical frond strip.
	// IMPORTANT WebGPU UV convention: texture canvas y=0 (frond TIP) is v=0, canvas y=S (stem BASE) is v=1.
	// Therefore w=0 (at crown/stem origin) maps to v = 1.0, and w=1 (outer frond tip) maps to v = 0.0!
	// When `edgeDroop > 0`, builds a 5-across arched umbrella cross-section so palm pinnae arch up slightly
	// from the midrib and cascade gracefully downward toward their tips.
	frond( origin, yaw, len, width, pitch0, droop, segs, tint, swayAmp, vFold = 0.14, twist = 0, edgeDroop = 0 ) {

		const ux = Math.cos( yaw ), uz = Math.sin( yaw );
		const px = - uz, pz = ux;
		const p = origin.clone();
		const step = len / segs;
		const use5 = edgeDroop > 0.001;
		const rows = [];

		for ( let i = 0; i <= segs; i ++ ) {

			const w = i / segs; // 0 = base at trunk, 1 = pointed tip
			const uvV = 1.0 - w; // FIXED: base -> v=1.0 (bottom of canvas), tip -> v=0.0 (top of canvas)
			const elev = pitch0 - droop * Math.pow( w, 1.55 );
			const ce = Math.cos( elev ), se = Math.sin( elev );
			const hx = ce * ux, hy = se, hz = ce * uz;
			let tx = - pz * hy, ty = pz * hx - px * hz, tz = px * hy;
			const tl = Math.hypot( tx, ty, tz ) || 1;
			tx /= tl; ty /= tl; tz /= tl;

			const tw = twist * w;
			const qx = px * Math.cos( tw ) + tx * Math.sin( tw );
			const qy = ty * Math.sin( tw );
			const qz = pz * Math.cos( tw ) + tz * Math.sin( tw );

			const halfW = width * 0.5;
			const sw = swayAmp * w * w;
			const c = tint.clone().multiplyScalar( 0.72 + 0.34 * Math.min( 1, w * 1.35 ) );

			if ( use5 ) {

				// 5-across umbrella profile: outerL(-1), midL(-0.48), rachis(0), midR(0.48), outerR(1)
				const shoulderLift = vFold * halfW * ( 1 - 0.35 * w );
				const tipDrop = - edgeDroop * halfW * ( 0.45 + 0.55 * Math.sin( Math.PI * Math.min( 1, w * 1.15 ) ) );

				const nMidX = tx * 0.45, nMidY = ty * 0.45 + 0.55, nMidZ = tz * 0.45;
				const nLX = nMidX - qx * 0.38, nLY = nMidY - qy * 0.38, nLZ = nMidZ - qz * 0.38;
				const nRX = nMidX + qx * 0.38, nRY = nMidY + qy * 0.38, nRZ = nMidZ + qz * 0.38;

				const v0 = this.v( p.x - qx * halfW + tx * tipDrop, p.y - qy * halfW + ty * tipDrop, p.z - qz * halfW + tz * tipDrop, nLX, nLY, nLZ, 0.0, uvV, c, sw );
				const v1 = this.v( p.x - qx * halfW * 0.48 + tx * shoulderLift, p.y - qy * halfW * 0.48 + ty * shoulderLift, p.z - qz * halfW * 0.48 + tz * shoulderLift, nMidX, nMidY, nMidZ, 0.26, uvV, c, sw );
				const v2 = this.v( p.x, p.y, p.z, nMidX, nMidY, nMidZ, 0.5, uvV, c, sw );
				const v3 = this.v( p.x + qx * halfW * 0.48 + tx * shoulderLift, p.y + qy * halfW * 0.48 + ty * shoulderLift, p.z + qz * halfW * 0.48 + tz * shoulderLift, nMidX, nMidY, nMidZ, 0.74, uvV, c, sw );
				const v4 = this.v( p.x + qx * halfW + tx * tipDrop, p.y + qy * halfW + ty * tipDrop, p.z + qz * halfW + tz * tipDrop, nRX, nRY, nRZ, 1.0, uvV, c, sw );
				rows.push( [ v0, v1, v2, v3, v4 ] );

			} else {

				const foldLift = vFold * halfW;
				const nx = tx * 0.5, ny = ty * 0.5 + 0.5, nz = tz * 0.5;
				const vL = this.v( p.x - qx * halfW + tx * foldLift, p.y - qy * halfW + ty * foldLift, p.z - qz * halfW + tz * foldLift, nx, ny, nz, 0, uvV, c, sw );
				const vM = this.v( p.x, p.y, p.z, nx, ny, nz, 0.5, uvV, c, sw );
				const vR = this.v( p.x + qx * halfW + tx * foldLift, p.y + qy * halfW + ty * foldLift, p.z + qz * halfW + tz * foldLift, nx, ny, nz, 1, uvV, c, sw );
				rows.push( [ vL, vM, vR ] );

			}

			p.x += hx * step;
			p.y += hy * step;
			p.z += hz * step;

		}

		for ( let i = 0; i < segs; i ++ ) {

			const a = rows[ i ], b = rows[ i + 1 ];
			const cols = a.length - 1;
			for ( let k = 0; k < cols; k ++ ) {

				this.quad( a[ k ], a[ k + 1 ], b[ k + 1 ], b[ k ] );

			}

		}

	}

	blob( cx, cy, cz, rx, ry, rz, detail, warp, colAt, seed ) {

		const ico = new IcosahedronGeometry( 1, detail );
		const pos = ico.getAttribute( 'position' );
		const idx = ico.index;
		const u = seed * 0.37;
		const base = this.n;
		const deform = ( x, y, z ) => 1 + warp * (
			Math.sin( x * 2.9 + u ) * Math.cos( y * 2.3 + u * 1.7 ) +
			0.6 * Math.sin( z * 4.1 + x * 3.3 + u * 0.6 ) * Math.cos( y * 3.7 - z * 2.1 ) +
			0.35 * Math.sin( x * 7.3 + z * 6.1 + u )
		);
		for ( let i = 0; i < pos.count; i ++ ) {

			const x = pos.getX( i ), y = pos.getY( i ), z = pos.getZ( i );
			const g = deform( x, y, z );
			const px = cx + x * rx * g;
			const py = cy + y * ry * g;
			const pz = cz + z * rz * g;
			const nx = x / ( rx || 1 ), ny = y / ( ry || 1 ), nz = z / ( rz || 1 );
			const nl = Math.hypot( nx, ny, nz ) || 1;
			this.v( px, py, pz, nx / nl, ny / nl, nz / nl, 2.2, ( y + 1 ) * 0.5, colAt( y, ( y + 1 ) * 0.5, g ), 0 );

		}
		if ( idx ) {

			for ( let i = 0; i < idx.count; i += 3 ) {

				this.idx.push( base + idx.getX( i ), base + idx.getX( i + 1 ), base + idx.getX( i + 2 ) );

			}

		} else {

			for ( let i = 0; i < pos.count; i += 3 ) {

				this.idx.push( base + i, base + i + 1, base + i + 2 );

			}

		}

	}

}

function populateLeafCrown( builder, rand, lobes, center, halfH, cardsPerLobe, lodSkip, isLod, cDark, cBright, sizeMul, swayAmp, ySquash = 0.85 ) {

	const dir = new Vector3();
	const nrm = new Vector3();
	const out = new Vector3();
	const pt = new Vector3();
	for ( const lobe of lobes ) {

		for ( let i = 0; i < cardsPerLobe; i ++ ) {

			const y = rand() * 2 - 1;
			const az = rand() * Math.PI * 2;
			const rXZ = Math.sqrt( Math.max( 0, 1 - y * y ) );
			dir.set( rXZ * Math.cos( az ), y * ySquash, rXZ * Math.sin( az ) ).normalize();
			const dist = lobe.r * ( 0.48 + 0.52 * Math.sqrt( rand() ) );
			pt.copy( lobe.c ).addScaledVector( dir, dist );
			out.subVectors( pt, center ).normalize();
			nrm.copy( dir ).multiplyScalar( 0.52 ).addScaledVector( out, 0.48 );
			nrm.y += 0.28;
			nrm.normalize();

			const cardSize = lobe.r * sizeMul * ( 0.86 + 0.34 * rand() );
			const cardRot = rand() * Math.PI * 2;
			const hNorm = clamp01( ( pt.y - ( center.y - halfH ) ) / ( 2 * halfH ) );
			const shade = clamp01( 0.16 + 0.52 * hNorm + 0.32 * ( dist / lobe.r ) + ( rand() - 0.5 ) * 0.22 );
			const c = cDark.clone().lerp( cBright, shade ).multiplyScalar( 0.62 + 0.38 * shade );

			if ( ! isLod || i % lodSkip === 0 ) {

				builder.leafCard(
					pt.x, pt.y, pt.z,
					isLod ? cardSize * Math.sqrt( lodSkip ) * 0.94 : cardSize,
					cardRot, nrm, c,
					swayAmp * ( 0.58 + 0.42 * hNorm )
				);

			}

		}

	}

}

export function createInstancedFlora( builder, capacity ) {

	const geometry = new InstancedBufferGeometry();
	geometry.setAttribute( 'position', new Float32BufferAttribute( builder.pos, 3 ) );
	geometry.setAttribute( 'normal', new Float32BufferAttribute( builder.nor, 3 ) );
	geometry.setAttribute( 'uv', new Float32BufferAttribute( builder.uv, 2 ) );
	geometry.setAttribute( 'color', new Float32BufferAttribute( builder.col, 3 ) );
	geometry.setAttribute( 'aFlora', new Float32BufferAttribute( builder.flora, 4 ) );
	geometry.setIndex( builder.idx );

	const data = new Float32Array( capacity * FLORA_RECORD );
	const buffer = new InstancedInterleavedBuffer( data, FLORA_RECORD );
	geometry.setAttribute( 'aPosScale', new InterleavedBufferAttribute( buffer, 4, 0 ) );
	geometry.setAttribute( 'aQuat', new InterleavedBufferAttribute( buffer, 4, 4 ) );
	geometry.setAttribute( 'aColorScale', new InterleavedBufferAttribute( buffer, 4, 8 ) );
	geometry.instanceCount = 0;

	return { geometry, data, buffer, capacity };

}

// ---------------------------------------------------------------------------
// Species Builders — Photorealistic Tropical Island & Dread Swamp Habitats
// ---------------------------------------------------------------------------

export function palmLeanOf( seed ) {

	const rand = mulberry32( seed );
	const h = 9.5 + rand() * 8.5;
	return { a: rand() * Math.PI * 2, bend: ( 0.14 + rand() * 0.24 ) * h };

}

// 1. Coconut Palm Tree (FIXED frond orientation + 3D arched pinnate umbrella profile, Images 3/4/5!)
export function buildPalm( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const height = 9.5 + rand() * 8.5;
	const leanAng = rand() * Math.PI * 2;
	const bend = ( 0.14 + rand() * 0.24 ) * height;
	const pts = [], radii = [];
	const segs = isLod ? 4 : 11;
	for ( let i = 0; i <= segs; i ++ ) {

		const t = i / segs;
		// Natural S-curve coconut trunk: leans out, then lifts subtly toward sunlight at the crown
		const sBend = bend * ( t * t * ( 1.15 - 0.18 * t ) );
		pts.push( new Vector3(
			Math.cos( leanAng ) * sBend,
			- 0.55 + ( height + 0.55 ) * t,
			Math.sin( leanAng ) * sBend
		) );
		radii.push(
			0.25 * ( 1 - 0.44 * t ) * ( 1 + 0.065 * Math.sin( t * 52 ) ) * ( 1 + 0.85 * Math.pow( 1 - t, 8 ) )
		);

	}
	b.tube(
		pts, radii, isLod ? 5 : 8,
		( t ) => col( 0.44, 0.39, 0.32 ).lerp( col( 0.34, 0.30, 0.24 ), t * 0.75 ),
		( t ) => t * t * 0.026
	);

	const crown = pts[ segs ];
	const fronds = isLod ? 12 : 19;
	for ( let i = 0; i < fronds; i ++ ) {

		const frac = i / fronds;
		// Golden-angle spiral phyllotaxis for authentic palm rosette
		const yaw = i * 2.39996 + ( rand() - 0.5 ) * 0.22;
		// 3 natural tiers: erect inner spear fronds, arching lush mid canopy, heavy drooping outer fronds
		const tier = frac;
		const pitch = tier < 0.25
			? 0.96 + rand() * 0.28
			: tier < 0.70
				? 0.54 - ( tier - 0.25 ) * 0.65 + ( rand() - 0.5 ) * 0.14
				: 0.08 - ( tier - 0.70 ) * 0.55 + ( rand() - 0.5 ) * 0.12;
		const droop = tier < 0.25
			? 0.78 + rand() * 0.30
			: tier < 0.70
				? 1.15 + rand() * 0.35
				: 1.48 + rand() * 0.38;
		const len = ( 3.4 + height * 0.16 ) * ( tier < 0.25 ? 0.78 : tier < 0.70 ? 1.04 : 0.94 ) * ( 0.88 + rand() * 0.22 );
		// Realistic slender palm frond proportion (width ~ 0.46 * len)
		const width = len * ( 0.42 + rand() * 0.09 );
		const tint = tier < 0.25
			? col( 0.78, 0.92, 0.58 )
			: tier < 0.75
				? col( 0.68, 0.84, 0.52 ).lerp( col( 0.86, 0.92, 0.62 ), rand() )
				: col( 0.64, 0.76, 0.46 ).lerp( col( 0.78, 0.74, 0.42 ), rand() * 0.45 );
		const twist = ( rand() - 0.5 ) * 0.42;
		const yOff = 0.06 - tier * 0.34;
		b.frond(
			new Vector3( crown.x, crown.y + yOff, crown.z ),
			yaw, len, width, pitch, droop,
			isLod ? 3 : 5, tint, 0.065,
			0.18, twist, isLod ? 0 : 0.24
		);

	}

	if ( ! isLod ) {

		// Dried golden-brown skirt fronds hanging below the crown
		for ( let i = 0; i < 4; i ++ ) {

			const yaw = ( i / 4 ) * Math.PI * 2 + rand() * 0.7;
			const len = 1.9 + rand() * 0.8;
			b.frond(
				new Vector3( crown.x, crown.y - 0.42, crown.z ),
				yaw, len, len * 0.44, - 0.35, 1.05, 4,
				col( 0.52, 0.44, 0.26 ), 0.045, 0.10, 0, 0.15
			);

		}
		// Clustered coconuts tucked beneath the fronds
		for ( let i = 0; i < 6; i ++ ) {

			const yaw = ( i / 6 ) * Math.PI * 2 + rand() * 0.4;
			const r = 0.26 + rand() * 0.16;
			const nutCol = rand() < 0.55 ? col( 0.34, 0.44, 0.16 ) : col( 0.38, 0.28, 0.14 );
			b.blob( crown.x + Math.cos( yaw ) * r, crown.y - 0.48 - rand() * 0.16, crown.z + Math.sin( yaw ) * r, 0.16, 0.20, 0.16, 1, 0.08, () => nutCol, seed + i );

		}

	}
	return b;

}

// 2. Tropical Tree Fern (fixed frond UV + lush deep emerald fronds)
export function buildTreeFern( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const branched = ( seed & 1 ) === 0;
	const height = branched ? 11.5 + rand() * 5.5 : 7.8 + rand() * 4.5;
	const leanAng = rand() * Math.PI * 2;
	const bend = ( rand() - 0.5 ) * 0.07 * height;
	const bx = Math.cos( leanAng ) * bend, bz = Math.sin( leanAng ) * bend;
	const r0 = branched ? height * 0.028 : height * 0.036;
	const segs = isLod ? 4 : 8;
	const pts = [], radii = [];
	for ( let i = 0; i <= segs; i ++ ) {

		const t = i / segs;
		pts.push( new Vector3( bx * t * t, - 0.6 + ( height + 0.6 ) * t, bz * t * t ) );
		const buttress = 1 + ( branched ? 1.4 : 1.7 ) * Math.pow( 1 - t, 5 );
		radii.push( r0 * ( 1 - 0.48 * t ) * buttress );

	}
	const trunkCol = ( t ) => col( 0.26, 0.24, 0.17 ).lerp( col( 0.34, 0.36, 0.22 ), t );
	b.tube( pts, radii, isLod ? 5 : 7, trunkCol, ( t ) => t * t * 0.014 );

	const roots = 12;
	const rootH = height * ( branched ? 0.20 : 0.26 );
	for ( let i = 0; i < roots; i ++ ) {

		const ang = ( i / roots ) * Math.PI * 2 + ( rand() - 0.5 ) * 0.3;
		const spread = r0 * ( 2.5 + rand() * 2.0 );
		const hTop = rootH * ( 0.65 + rand() * 0.45 );
		const midR = spread * ( 0.58 + rand() * 0.18 );
		if ( ! isLod || i % 3 === 0 ) {

			b.tube(
				[
					new Vector3( Math.cos( ang ) * r0 * 0.85, hTop, Math.sin( ang ) * r0 * 0.85 ),
					new Vector3( Math.cos( ang + 0.08 ) * midR, hTop * 0.45, Math.sin( ang + 0.08 ) * midR ),
					new Vector3( Math.cos( ang ) * spread, - 0.6, Math.sin( ang ) * spread ),
				],
				[ 0.045, 0.055, 0.03 ],
				isLod ? 3 : 4,
				( t ) => col( 0.20, 0.18, 0.13 ).lerp( col( 0.14, 0.13, 0.10 ), t ),
				() => 0
			);

		}

	}

	const top = pts[ segs ];
	if ( branched ) {

		const span = height * ( 0.25 + rand() * 0.05 );
		const lift = span * 0.45;
		for ( let i = 0; i < 6; i ++ ) {

			const ang = ( i / 6 ) * Math.PI * 2 + rand() * 0.45;
			const r = span * ( 0.62 + rand() * 0.25 );
			const tx = top.x + Math.cos( ang ) * r;
			const tz = top.z + Math.sin( ang ) * r;
			const ty = top.y + lift * ( 0.35 + rand() * 0.25 );
			if ( ! isLod ) {

				b.tube(
					[
						new Vector3( top.x, top.y - 0.4, top.z ),
						new Vector3( top.x + Math.cos( ang ) * r * 0.5, top.y + lift * 0.25, top.z + Math.sin( ang ) * r * 0.5 ),
						new Vector3( tx, ty, tz ),
					],
					[ r0 * 0.48, r0 * 0.3, r0 * 0.14 ],
					5, trunkCol, ( t ) => 0.01 + t * 0.015
				);

			}
			for ( let k = 0; k < 3; k ++ ) {

				const fYaw = ang + ( k - 1 ) * 0.52 + ( rand() - 0.5 ) * 0.2;
				const fLen = height * ( 0.20 + rand() * 0.07 );
				const tint = col( 0.64, 0.80, 0.44 ).lerp( col( 0.82, 0.94, 0.56 ), rand() );
				b.frond( new Vector3( tx * 0.65 + top.x * 0.35, ty - 0.15, tz * 0.65 + top.z * 0.35 ), fYaw, fLen, fLen * 0.44, 0.48 + rand() * 0.32, 1.1 + rand() * 0.4, isLod ? 3 : 6, tint, 0.05, 0.16 );

			}

		}
		for ( let i = 0; i < 8; i ++ ) {

			const fYaw = ( i / 8 ) * Math.PI * 2 + rand() * 0.3;
			const fLen = height * ( 0.22 + rand() * 0.06 );
			const tint = col( 0.58, 0.76, 0.38 ).lerp( col( 0.78, 0.90, 0.52 ), rand() );
			b.frond( new Vector3( top.x, top.y - 0.25, top.z ), fYaw, fLen, fLen * 0.42, 0.72 + rand() * 0.25, 1.35 + rand() * 0.35, isLod ? 3 : 6, tint, 0.055, 0.15 );

		}

	} else {

		const count = isLod ? 12 : 20;
		for ( let i = 0; i < count; i ++ ) {

			const t = i / count;
			const fYaw = i * 2.39996 + ( rand() - 0.5 ) * 0.18;
			const ring = t < 0.35 ? 0 : t < 0.75 ? 1 : 2;
			const pitch = ring === 0 ? 1.0 + rand() * 0.22 : ring === 1 ? 0.52 + rand() * 0.25 : 0.0 + rand() * 0.22;
			const droop = ring === 0 ? 0.8 + rand() * 0.3 : ring === 1 ? 1.15 + rand() * 0.35 : 1.38 + rand() * 0.35;
			const fLen = height * ( ring === 1 ? 0.40 : 0.33 ) * ( 0.88 + rand() * 0.24 );
			const tint = col( 0.62, 0.80, 0.42 ).lerp( col( 0.84, 0.96, 0.56 ), 1 - ring * 0.25 + ( rand() - 0.5 ) * 0.2 );
			const twist = ( rand() - 0.5 ) * 0.32;
			b.frond( new Vector3( top.x, top.y - ring * 0.16, top.z ), fYaw, fLen, fLen * 0.44, pitch, droop, isLod ? 3 : 6, tint, 0.06, 0.16, twist );

		}

	}
	return b;

}

// 3. Lush Tropical Broadleaf Canopy Tree (coastal sea-almond / rainforest giant)
export function buildBroadleaf( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const height = 12.5 + rand() * 10.5;
	const bend = ( rand() - 0.5 ) * 0.13 * height;
	const ang = rand() * Math.PI * 2;
	const bx = Math.cos( ang ) * bend, bz = Math.sin( ang ) * bend;
	const r0 = height * 0.032;
	const trunkTop = height * 0.70;
	const spine = ( t ) => new Vector3( bx * t * t + Math.sin( t * 5 + seed ) * 0.008 * height, - 0.75 + ( trunkTop + 0.75 ) * t, bz * t * t );
	const segs = isLod ? 3 : 7;
	const pts = [], radii = [];
	for ( let i = 0; i <= segs; i ++ ) {

		const t = i / segs;
		pts.push( spine( t ) );
		radii.push( r0 * ( 1 - 0.56 * t ) * ( 1 + 1.45 * Math.pow( 1 - t, 6 ) ) );

	}
	const barkA = () => col( 0.34, 0.28, 0.22 );
	const barkB = () => col( 0.25, 0.22, 0.17 );
	b.tube( pts, radii, isLod ? 5 : 8, ( t ) => barkA().lerp( barkB(), t ), ( t ) => t * t * 0.012 );

	// Sculpted root buttress flares on near LOD
	if ( ! isLod ) {

		for ( let i = 0; i < 5; i ++ ) {

			const ra = ( i / 5 ) * Math.PI * 2 + rand() * 0.5;
			const spread = r0 * ( 2.2 + rand() * 1.4 );
			b.tube(
				[
					new Vector3( Math.cos( ra ) * r0 * 0.4, height * 0.14, Math.sin( ra ) * r0 * 0.4 ),
					new Vector3( Math.cos( ra ) * spread * 0.6, height * 0.04, Math.sin( ra ) * spread * 0.6 ),
					new Vector3( Math.cos( ra ) * spread, - 0.7, Math.sin( ra ) * spread ),
				],
				[ r0 * 0.38, r0 * 0.28, r0 * 0.14 ],
				4, ( t ) => col( 0.26, 0.23, 0.17 ).lerp( col( 0.22, 0.26, 0.14 ), t * 0.45 ), () => 0
			);

		}

	}

	const apex = spine( 1 );
	const crownR = height * ( 0.32 + rand() * 0.08 );
	const crownH = crownR * ( 0.72 + rand() * 0.18 );
	const baseC = apex.y - crownH * 0.08;
	const center = new Vector3( apex.x, baseC, apex.z );
	const lobes = [ { c: new Vector3( apex.x, baseC + crownH * 0.52, apex.z ), r: crownR * 0.62 } ];
	for ( let i = 0; i < 7; i ++ ) {

		const a = ( i / 7 ) * Math.PI * 2 + rand() * 0.65;
		const dist = crownR * ( 0.52 + 0.28 * rand() );
		const lc = new Vector3( apex.x + Math.cos( a ) * dist, baseC + ( rand() - 0.38 ) * crownH * 0.85, apex.z + Math.sin( a ) * dist );
		const lr = crownR * ( 0.46 + 0.18 * rand() );
		lobes.push( { c: lc, r: lr } );
		const fork = spine( 0.54 + 0.36 * rand() );
		if ( ! isLod ) {

			const tip = new Vector3().lerpVectors( fork, lc, 0.86 );
			const mid = new Vector3().lerpVectors( fork, tip, 0.5 );
			mid.y += dist * 0.18;
			b.tube( [ fork, mid, tip ], [ r0 * 0.42, r0 * 0.26, r0 * 0.11 ], 5, ( t ) => barkA().lerp( barkB(), 0.3 + t * 0.4 ), ( t ) => 0.004 + t * 0.008 );

		}

	}
	populateLeafCrown( b, rand, lobes, center, crownH, 16, 4, isLod, col( 0.24, 0.40, 0.17 ), col( 0.58, 0.74, 0.34 ), 1.06, 0.028 );
	return b;

}

// 4. Giant Tropical Banana / Heliconia / Bird-of-Paradise Clump (Dense Beach Forest hero plant, Image 3!)
export function buildTropicalBanana( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const stems = isLod ? 2 : 3 + ( ( rand() * 2 ) | 0 );

	for ( let s = 0; s < stems; s ++ ) {

		const sAng = ( s / stems ) * Math.PI * 2 + rand() * 0.8;
		const sDist = s === 0 ? 0 : 0.35 + rand() * 0.45;
		const ox = Math.cos( sAng ) * sDist;
		const oz = Math.sin( sAng ) * sDist;
		const h = ( s === 0 ? 2.6 : 1.7 ) + rand() * 1.5;
		const lean = 0.15 + rand() * 0.35;
		const r0 = 0.11 + rand() * 0.05;
		const top = new Vector3( ox + Math.cos( sAng ) * lean, h, oz + Math.sin( sAng ) * lean );

		// Glossy sheathing green pseudostem
		b.tube(
			[
				new Vector3( ox, - 0.25, oz ),
				new Vector3( ox + Math.cos( sAng ) * lean * 0.45, h * 0.5, oz + Math.sin( sAng ) * lean * 0.45 ),
				top,
			],
			[ r0 * 1.35, r0 * 0.95, r0 * 0.65 ],
			isLod ? 4 : 6,
			( t ) => col( 0.24, 0.36, 0.14 ).lerp( col( 0.44, 0.62, 0.24 ), t ),
			( t ) => t * t * 0.02
		);

		// Radiating giant paddle leaves fanning out dramatically
		const leaves = isLod ? 4 : 6 + ( ( rand() * 3 ) | 0 );
		for ( let k = 0; k < leaves; k ++ ) {

			const yaw = ( k / leaves ) * Math.PI * 2 + sAng + ( rand() - 0.5 ) * 0.42;
			const tier = k / leaves;
			const len = ( 1.85 + rand() * 1.15 ) * ( s === 0 ? 1.0 : 0.85 );
			const width = len * ( 0.36 + rand() * 0.08 );
			const pitch = 1.05 - tier * 0.65 + ( rand() - 0.5 ) * 0.16;
			const droop = 0.95 + tier * 0.72 + rand() * 0.25;
			const tint = col( 0.66, 0.84, 0.48 ).lerp( col( 0.86, 0.96, 0.62 ), rand() );
			const twist = ( rand() - 0.5 ) * 0.38;
			b.frond(
				new Vector3( top.x, top.y - tier * 0.35, top.z ),
				yaw, len, width, pitch, droop,
				isLod ? 2 : 4, tint, 0.05, 0.12, twist, isLod ? 0 : 0.16
			);

		}

	}
	return b;

}

// 5. Estuarine Red Mangrove with Tangled Stilt/Prop Roots & Aerial Drop Roots (Dread Swamp signature, Image 1 + island29!)
export function buildMangrove( seed, isLod ) {

	const rand = mulberry32( seed );
	const b = new FloraBuilder();
	const height = 7.5 + rand() * 6.5;
	const rootArchY = 1.35 + rand() * 0.95;
	const barkCol = ( t ) => col( 0.34, 0.30, 0.24 ).lerp( col( 0.26, 0.24, 0.18 ), t );
	const wetRootCol = ( t ) => col( 0.32, 0.28, 0.21 ).lerp( col( 0.15, 0.14, 0.11 ), t );

	// Gnarled multi-stem central trunk elevated above the stilt root cage
	const stems = isLod ? 1 : 1 + ( rand() < 0.65 ? 1 : 0 );
	const crowns = [];
	for ( let s = 0; s < stems; s ++ ) {

		const sa = rand() * Math.PI * 2;
		const lean = ( s === 0 ? 0.5 : 1.4 ) + rand() * 0.9;
		const h = height * ( s === 0 ? 1.0 : 0.78 );
		const top = new Vector3( Math.cos( sa ) * lean, h * 0.76, Math.sin( sa ) * lean );
		b.tube(
			[
				new Vector3( 0, rootArchY * 0.45, 0 ),
				new Vector3( Math.cos( sa ) * lean * 0.45, h * 0.42, Math.sin( sa ) * lean * 0.45 ),
				top,
			],
			[ 0.24, 0.17, 0.10 ],
			isLod ? 5 : 7,
			barkCol,
			( t ) => t * t * 0.012
		);
		crowns.push( { top, h } );

	}

	// Dense interlocking cage of arching prop/stilt roots plunging well below waterline (y = -1.45m)
	const rootCount = isLod ? 9 : 20;
	for ( let i = 0; i < rootCount; i ++ ) {

		const ang = ( i / rootCount ) * Math.PI * 2 + ( rand() - 0.5 ) * 0.36;
		const spread = 1.65 + rand() * 2.55;
		const startH = rootArchY * ( 0.65 + rand() * 1.1 );
		const fx = Math.cos( ang ) * spread, fz = Math.sin( ang ) * spread;
		const knee = new Vector3( fx * 0.56, startH + 0.22 + rand() * 0.32, fz * 0.56 );

		b.tube(
			[
				new Vector3( Math.cos( ang ) * 0.14, startH, Math.sin( ang ) * 0.14 ),
				knee,
				new Vector3( fx * 0.88, startH * 0.34, fz * 0.88 ),
				new Vector3( fx, - 1.45, fz ),
			],
			[ 0.105, 0.082, 0.056, 0.036 ],
			isLod ? 3 : 5,
			wetRootCol,
			() => 0
		);

		// Forked secondary stilt root branching off the knee into the blackwater
		if ( ! isLod && i % 2 === 0 ) {

			const forkOff = ( rand() < 0.5 ? 1 : - 1 ) * ( 0.45 + rand() * 0.45 );
			const sx = - Math.sin( ang ) * forkOff;
			const sz = Math.cos( ang ) * forkOff;
			b.tube(
				[
					knee,
					new Vector3( fx * 0.90 + sx * 0.6, startH * 0.38, fz * 0.90 + sz * 0.6 ),
					new Vector3( fx * 1.06 + sx, - 1.35, fz * 1.06 + sz ),
				],
				[ 0.052, 0.036, 0.022 ],
				4, wetRootCol, () => 0
			);

		}

	}

	// Broad, lush, domed glossy dark-emerald mangrove canopy
	const mainTop = crowns[ 0 ].top;
	const crownR = height * ( 0.44 + rand() * 0.11 );
	const crownH = crownR * 0.56;
	const lobes = [ { c: new Vector3( mainTop.x, mainTop.y + crownH * 0.48, mainTop.z ), r: crownR * 0.62 } ];
	for ( let i = 0; i < 7; i ++ ) {

		const a = ( i / 7 ) * Math.PI * 2 + rand() * 0.58;
		const dist = crownR * ( 0.50 + 0.32 * rand() );
		const lc = new Vector3( mainTop.x + Math.cos( a ) * dist, mainTop.y + ( rand() - 0.28 ) * crownH * 0.62, mainTop.z + Math.sin( a ) * dist );
		lobes.push( { c: lc, r: crownR * ( 0.44 + 0.16 * rand() ) } );

		// Hanging aerial drop-roots descending from outer mangrove branches
		if ( ! isLod && rand() < 0.5 ) {

			b.tube(
				[
					new Vector3( lc.x * 0.85, lc.y - 0.4, lc.z * 0.85 ),
					new Vector3( lc.x * 0.88 + ( rand() - 0.5 ) * 0.25, lc.y * 0.45, lc.z * 0.88 + ( rand() - 0.5 ) * 0.25 ),
					new Vector3( lc.x * 0.92, - 0.5, lc.z * 0.92 ),
				],
				[ 0.024, 0.018, 0.014 ], 3, () => col( 0.28, 0.25, 0.18 ), ( t ) => 0.02 * Math.sin( t * Math.PI )
			);

		}

	}

	populateLeafCrown( b, rand, lobes, new Vector3( mainTop.x, mainTop.y + crownH * 0.25, mainTop.z ), crownH, 16, 4, isLod, col( 0.24, 0.40, 0.16 ), col( 0.58, 0.74, 0.32 ), 1.06, 0.024, 0.72 );
	return b;

}

// 6. Ancient Buttressed Bald Cypress Swamp Giant (THE signature towering hero tree of Image 1 "STILLWATER"!)
export function buildBaldCypress( seed, isLod ) {

